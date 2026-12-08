#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <torch/extension.h>

// Kept for A/B benchmarking: the original kernel, which writes the running max
// to global memory k^2 times and cannot produce indices.
__global__ void maxpool_kernel_v1(
	const float *__restrict__ input,
	const int kernel_size,
	const int stride,
	const int C,
	const int H,
	const int W,
	float *__restrict__ output)
{
	const int h = blockIdx.y * blockDim.y + threadIdx.y;
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	const int nc = blockIdx.z;

	const int n = nc / C;
	const int c = nc % C;

	const int H_out = (H - kernel_size) / stride + 1;
	const int W_out = (W - kernel_size) / stride + 1;

	if (h >= H_out || w >= W_out)
	{
		return;
	}

	const int input_channel_addr = n * C * H * W + c * H * W;
	const float *input_ij = input + input_channel_addr;

	const int output_channel_addr = n * C * H_out * W_out + c * H_out * W_out;
	float *output_ij = output + output_channel_addr;

	for (int p = 0; p < kernel_size; p++)
	{
		const int iy = h * stride + p;
		for (int q = 0; q < kernel_size; q++)
		{
			const int ix = w * stride + q;
			const int row = iy * W;
			float val = input_ij[row + ix];
			if (p == 0 && q == 0)
			{
				output_ij[h * W_out + w] = val;
			}
			else
			{
				output_ij[h * W_out + w] = fmaxf(output_ij[h * W_out + w], val);
			}
		}
	}
}

// Register accumulator: one store per output. indices (optional) records the
// winning offset within the (H, W) plane of the same (n, c), as int32: an int64
// index tensor would write as many bytes as the output itself.
__global__ void maxpool_kernel(
	const float *__restrict__ input,
	const int kernel_size,
	const int stride,
	const int C,
	const int H,
	const int W,
	float *__restrict__ output,
	int *__restrict__ indices)
{
	const int h = blockIdx.y * blockDim.y + threadIdx.y;
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	const int nc = blockIdx.z;

	const int n = nc / C;
	const int c = nc % C;

	const int H_out = (H - kernel_size) / stride + 1;
	const int W_out = (W - kernel_size) / stride + 1;

	if (h >= H_out || w >= W_out)
	{
		return;
	}

	const float *input_ij = input + (n * C + c) * H * W;

	float maxv = -INFINITY;
	int best = 0;
	for (int p = 0; p < kernel_size; p++)
	{
		const int row = (h * stride + p) * W;
		for (int q = 0; q < kernel_size; q++)
		{
			const int idx = row + w * stride + q;
			const float val = input_ij[idx];
			if (val > maxv)
			{
				maxv = val;
				best = idx;
			}
		}
	}

	const int out_idx = nc * H_out * W_out + h * W_out + w;
	output[out_idx] = maxv;
	if (indices != nullptr)
	{
		indices[out_idx] = best;
	}
}

__global__ void maxpool_backward_kernel(
	const float *__restrict__ grad_output,
	const int *__restrict__ indices,
	float *__restrict__ grad_input,
	const int H,
	const int W,
	const int H_out,
	const int W_out)
{
	const int h = blockIdx.y * blockDim.y + threadIdx.y;
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	const int nc = blockIdx.z;

	if (h >= H_out || w >= W_out)
	{
		return;
	}

	const int out_idx = nc * H_out * W_out + h * W_out + w;
	const int in_idx = nc * H * W + indices[out_idx];

	// atomicAdd rather than a store: with stride < kernel_size one input can win
	// several windows. With stride >= kernel_size this is a plain scatter.
	atomicAdd(&grad_input[in_idx], grad_output[out_idx]);
}

// Shared launcher: legacy picks the original kernel, with_indices only has an
// effect on the current one.
static std::tuple<torch::Tensor, torch::Tensor> maxpool_forward(
	torch::Tensor input,
	const int kernel_size,
	int stride,
	const bool legacy,
	const bool with_indices)
{
	TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
	TORCH_CHECK(
		input.scalar_type() == torch::kFloat32,
		"only float32 is supported");
	TORCH_CHECK(input.is_contiguous(), "input must be contiguous");

	if (stride < 0)
	{
		stride = kernel_size;
	}

	const int64_t n = input.numel();
	const int N = input.size(0);
	const int C = input.size(1);
	const int H = input.size(2);
	const int W = input.size(3);

	const int H_out = (H - kernel_size) / stride + 1;
	const int W_out = (W - kernel_size) / stride + 1;

	torch::Tensor output = torch::empty({N, C, H_out, W_out}, input.options());
	torch::Tensor indices;
	if (with_indices)
	{
		indices = torch::empty(
			{N, C, H_out, W_out}, input.options().dtype(torch::kInt32));
	}
	if (n == 0)
	{
		return {output, indices};
	}

	// one thread per output pixel, one blockIdx.z per (batch, channel)
	const dim3 block(32, 8);
	const dim3 grid((W_out + 31) / 32, (H_out + 7) / 8, N * C);
	if (legacy)
	{
		maxpool_kernel_v1<<<
			grid,
			block,
			0,
			at::cuda::getCurrentCUDAStream()>>>(
			input.data_ptr<float>(),
			kernel_size,
			stride,
			C,
			H,
			W,
			output.data_ptr<float>());
	}
	else
	{
		maxpool_kernel<<<
			grid,
			block,
			0,
			at::cuda::getCurrentCUDAStream()>>>(
			input.data_ptr<float>(),
			kernel_size,
			stride,
			C,
			H,
			W,
			output.data_ptr<float>(),
			with_indices ? indices.data_ptr<int>() : nullptr);
	}
	C10_CUDA_KERNEL_LAUNCH_CHECK();
	return {output, indices};
}

torch::Tensor my_maxpool(
	torch::Tensor input,
	const int kernel_size,
	int stride = -1)
{
	return std::get<0>(maxpool_forward(input, kernel_size, stride, false, false));
}

torch::Tensor my_maxpool_v1(
	torch::Tensor input,
	const int kernel_size,
	int stride = -1)
{
	return std::get<0>(maxpool_forward(input, kernel_size, stride, true, false));
}

std::tuple<torch::Tensor, torch::Tensor> my_maxpool_with_indices(
	torch::Tensor input,
	const int kernel_size,
	int stride = -1)
{
	return maxpool_forward(input, kernel_size, stride, false, true);
}

torch::Tensor my_maxpool_backward(
	torch::Tensor grad_output,
	torch::Tensor indices,
	const int H,
	const int W)
{
	TORCH_CHECK(
		grad_output.is_cuda() && indices.is_cuda(),
		"all tensors must be CUDA tensors");
	TORCH_CHECK(
		grad_output.scalar_type() == torch::kFloat32,
		"grad_output must be float32");
	TORCH_CHECK(
		indices.scalar_type() == torch::kInt32,
		"indices must be int32");
	TORCH_CHECK(
		grad_output.is_contiguous() && indices.is_contiguous(),
		"tensors must be contiguous");
	TORCH_CHECK(
		grad_output.dim() == 4 && indices.dim() == 4,
		"expected 4D grad_output and indices");
	TORCH_CHECK(
		grad_output.sizes() == indices.sizes(),
		"grad_output and indices must have the same shape");

	const int N = grad_output.size(0);
	const int C = grad_output.size(1);
	const int H_out = grad_output.size(2);
	const int W_out = grad_output.size(3);

	torch::Tensor grad_input =
		torch::zeros({N, C, H, W}, grad_output.options());

	if (grad_output.numel() == 0)
	{
		return grad_input;
	}

	const dim3 block(32, 8);
	const dim3 grid((W_out + 31) / 32, (H_out + 7) / 8, N * C);
	maxpool_backward_kernel<<<
		grid,
		block,
		0,
		at::cuda::getCurrentCUDAStream()>>>(
		grad_output.data_ptr<float>(),
		indices.data_ptr<int>(),
		grad_input.data_ptr<float>(),
		H,
		W,
		H_out,
		W_out);
	C10_CUDA_KERNEL_LAUNCH_CHECK();
	return grad_input;
}
