#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <torch/extension.h>

#define KERNEL_WIDTH 3
#define KERNEL_HEIGHT 3
#define KERNEL_RADIUS (KERNEL_WIDTH / 2)
#define KERNEL_MARGIN 2 * KERNEL_RADIUS
#define BLOCK_X 32
#define BLOCK_Y 8
#define ROWS_PER_THREAD 8 // rows per thread for register memory kernel

__global__ void conv2d_kernel_v1(
	const float *const input,
	const float *const weights,
	float *output,
	const int C_in,
	const int H,
	const int W,
	const int C_out)
{
	const int x = blockDim.x * blockIdx.x + threadIdx.x;
	const int y = blockDim.y * blockIdx.y + threadIdx.y;

	// tensor is 4D but we only get 3 dims with the grid, so
	// N and C are folded into the grid's z dim
	const int nc = blockIdx.z;
	const int n = nc / C_out;
	const int c = nc % C_out;

	const int H_out = H - (KERNEL_HEIGHT - 1);
	const int W_out = W - (KERNEL_WIDTH - 1);

	if (x >= W_out || y >= H_out)
	{
		return;
	}

	const int feature_map_size = W_out * H_out;
	const int kernel_size = KERNEL_WIDTH * KERNEL_HEIGHT;
	const int image_addr = n * C_in * H * W;

	const int output_channel_addr = c * feature_map_size;
	const int feature_map_addr = n * C_out * feature_map_size;
	float *out_nc = output + feature_map_addr + output_channel_addr;
	for (int k = 0; k < C_in; k++)
	{
		const int channel_addr = k * W * H;
		const float *const input_nk = input + image_addr + channel_addr;

		const int kernel_addr = k * kernel_size;
		const int weight_addr = c * C_in * kernel_size;

		const float *const weight_ck = weights + weight_addr + kernel_addr;

		float acc = 0.0f;
		for (int p = 0; p < KERNEL_HEIGHT; p++)
		{
			for (int q = 0; q < KERNEL_WIDTH; q++)
			{
				const int ix = x + q;
				const int iy = y + p;
				const int row = iy * W;
				acc += input_nk[row + ix] * weight_ck[(p * KERNEL_WIDTH) + q];
			}
		}
		out_nc[y * W_out + x] += acc;
	}
}

__global__ void conv2d_kernel(
	const float *const __restrict__ input,
	const float *const __restrict__ weights,
	float *output,
	const int C_in,
	const int H,
	const int W,
	const int C_out)
{
	const int x = blockDim.x * blockIdx.x + threadIdx.x;
	const int y0 = (blockIdx.y * blockDim.y + threadIdx.y) * ROWS_PER_THREAD;

	const int nc = blockIdx.z;
	const int n = nc / C_out;
	const int c = nc % C_out;

	const int H_out = H - (KERNEL_HEIGHT - 1);
	const int W_out = W - (KERNEL_WIDTH - 1);
	if (x >= W_out || y0 >= H_out)
		return; // no writes for tail threads

	const int image_addr = n * C_in * H * W;
	float *out_nc = output + n * C_out * W_out * H_out + c * W_out * H_out;

	float acc[ROWS_PER_THREAD] = {};

	for (int k = 0; k < C_in; k++)
	{
		const float *const input_nk = input + image_addr + k * W * H;
		const float *const weight_ck =
			weights + (c * C_in + k) * KERNEL_WIDTH * KERNEL_HEIGHT;
#pragma unroll
		for (int r = 0; r < ROWS_PER_THREAD + KERNEL_HEIGHT - 1; ++r)
		{
			const int iy = y0 + r;
			const int ir = iy * W;
			float slice[KERNEL_WIDTH];
#pragma unroll
			for (int kx = 0; kx < KERNEL_WIDTH; ++kx)
			{
				// const int ix = x + kx;
				slice[kx] = (iy < H) ? input_nk[ir + (x + kx)] : 0.0f;
			}
#pragma unroll
			for (int j = 0; j < ROWS_PER_THREAD; ++j)
			{
				const int ky = r - j;
				if (ky >= 0 && ky < KERNEL_HEIGHT)
				{
					const int row = ky * KERNEL_WIDTH;
#pragma unroll
					for (int kx = 0; kx < KERNEL_WIDTH; ++kx)
						acc[j] += slice[kx] * weight_ck[row + kx];
				}
			}
		}
	}
#pragma unroll
	for (int j = 0; j < ROWS_PER_THREAD; ++j)
	{
		const int y = y0 + j;
		if (y < H_out)
			out_nc[y * W_out + x] = acc[j];
	}
}

__global__ void conv2d_wgrad_kernel_v1(
	const float *const __restrict__ grad_output,
	const float *const __restrict__ input,
	float *grad_weight,
	const int N,
	const int C_in,
	const int C_out,
	const int H,
	const int W,
	const int H_out,
	const int W_out)
{
	const int idx = blockIdx.x * blockDim.x + threadIdx.x;
	const int total = C_out * C_in * KERNEL_WIDTH * KERNEL_HEIGHT;
	if (idx >= total)
	{
		return;
	}

	const int q = idx % KERNEL_WIDTH;
	const int p = (idx / KERNEL_WIDTH) % KERNEL_HEIGHT;
	const int tmp = idx / (KERNEL_WIDTH * KERNEL_HEIGHT);
	const int ci = tmp % C_in;
	const int co = tmp / C_in;

	float acc = 0.0f;
	for (int n = 0; n < N; ++n)
	{
		const float *dy = grad_output + (n * C_out + co) * H_out * W_out;
		const float *x = input + (n * C_in + ci) * H * W;
		for (int oy = 0; oy < H_out; ++oy)
		{
			const float *dy_row = dy + oy * W_out;
			const float *x_row = x + (oy + p) * W + q;
			for (int ox = 0; ox < W_out; ++ox)
			{
				acc += dy_row[ox] * x_row[ox];
			}
		}
	}
	grad_weight[idx] = acc;
}

__global__ void conv2d_wgrad_kernel(
	const float *const __restrict__ grad_output,
	const float *const __restrict__ input,
	float *grad_weight,
	const int N,
	const int C_in,
	const int C_out,
	const int H,
	const int W,
	const int H_out,
	const int W_out)
{
	const int co = blockIdx.x / C_in;
	const int ci = blockIdx.x % C_in;
	const int tid = threadIdx.x;

	const int HW_out = H_out * W_out;
	const int total = N * HW_out;

	int n = tid / HW_out;
	const int s0 = tid - n * HW_out;
	int oy = s0 / W_out;
	int ox = s0 - oy * W_out;

	float acc[KERNEL_WIDTH * KERNEL_HEIGHT] = {};
	for (int idx = tid; idx < total; idx += blockDim.x)
	{
		const float g =
			grad_output[((n * C_out + co) * H_out + oy) * W_out + ox];
		const float *x = input + ((n * C_in + ci) * H + oy) * W + ox;
#pragma unroll
		for (int p = 0; p < KERNEL_HEIGHT; ++p)
		{
#pragma unroll
			for (int q = 0; q < KERNEL_WIDTH; ++q)
			{
				acc[p * KERNEL_WIDTH + q] += g * x[p * W + q];
			}
		}

		ox += blockDim.x;
		while (ox >= W_out)
		{
			ox -= W_out;
			if (++oy == H_out)
			{
				oy = 0;
				++n;
			}
		}
	}

	__shared__ float smem[256];
	float *out = grad_weight + (co * C_in + ci) * KERNEL_WIDTH * KERNEL_HEIGHT;
#pragma unroll
	for (int t = 0; t < KERNEL_WIDTH * KERNEL_HEIGHT; ++t)
	{
		smem[tid] = acc[t];
		__syncthreads();
		for (int offset = blockDim.x / 2; offset > 0; offset /= 2)
		{
			if (tid < offset)
			{
				smem[tid] += smem[tid + offset];
			}
			__syncthreads();
		}
		if (tid == 0)
		{
			out[t] = smem[0];
		}
		__syncthreads();
	}
}

torch::Tensor my_convolution(torch::Tensor input, torch::Tensor weight)
{
	// input is  N, C, H, W
	// weight is O, C, 3, 3
	TORCH_CHECK(
		input.is_cuda() && weight.is_cuda(),
		"all tensors must be CUDA tensors");
	TORCH_CHECK(
		input.scalar_type() == torch::kFloat32 &&
			weight.scalar_type() == torch::kFloat32,
		"only float32 is supported");
	TORCH_CHECK(
		input.dim() == 4 && weight.dim() == 4,
		"expected 4D input and weight");
	TORCH_CHECK(
		weight.size(2) == 3 && weight.size(3) == 3,
		"kernel must be 3x3");
	TORCH_CHECK(input.size(1) == weight.size(1), "channel mismatch");
	TORCH_CHECK(
		input.is_contiguous() && weight.is_contiguous(),
		"tensors must be contiguous");
	int N = input.size(0);
	int C_in = input.size(1);
	int H = input.size(2);
	int W = input.size(3);
	int C_out = weight.size(0);
	const int H_out = H - (KERNEL_HEIGHT - 1);
	const int W_out = W - (KERNEL_WIDTH - 1);

	torch::Tensor output =
		torch::empty({N, C_out, H_out, W_out}, input.options());

	const int grid_x = std::ceil(static_cast<double>(W_out) / BLOCK_X);
	const int grid_y =
		std::ceil(static_cast<double>(H_out) / (BLOCK_Y * ROWS_PER_THREAD));
	const int grid_z = N * C_out;
	conv2d_kernel<<<
		dim3(grid_x, grid_y, grid_z),
		dim3(BLOCK_X, BLOCK_Y, 1),
		0,
		at::cuda::getCurrentCUDAStream()>>>(
		input.data_ptr<float>(),
		weight.data_ptr<float>(),
		output.data_ptr<float>(),
		C_in,
		H,
		W,
		C_out);
	C10_CUDA_KERNEL_LAUNCH_CHECK();
	return output;
}

static torch::Tensor conv_wgrad(
	torch::Tensor grad_output,
	torch::Tensor input,
	const bool legacy)
{
	TORCH_CHECK(
		grad_output.is_cuda() && input.is_cuda(),
		"all tensors must be CUDA tensors");
	TORCH_CHECK(
		grad_output.scalar_type() == torch::kFloat32 &&
			input.scalar_type() == torch::kFloat32,
		"only float32 is supported");
	TORCH_CHECK(
		grad_output.dim() == 4 && input.dim() == 4,
		"expected 4D grad_output and input");
	TORCH_CHECK(
		grad_output.is_contiguous() && input.is_contiguous(),
		"tensors must be contiguous");
	TORCH_CHECK(grad_output.size(0) == input.size(0), "batch size mismatch");

	const int N = input.size(0);
	const int C_in = input.size(1);
	const int H = input.size(2);
	const int W = input.size(3);
	const int C_out = grad_output.size(1);
	const int H_out = grad_output.size(2);
	const int W_out = grad_output.size(3);
	TORCH_CHECK(
		H_out == H - (KERNEL_HEIGHT - 1) && W_out == W - (KERNEL_WIDTH - 1),
		"grad_output spatial size must be input spatial size minus 2");

	torch::Tensor grad_weight = torch::empty(
		{C_out, C_in, KERNEL_HEIGHT, KERNEL_WIDTH},
		input.options());
	if (grad_weight.numel() == 0)
	{
		return grad_weight;
	}
	if (N == 0 || H_out == 0 || W_out == 0)
	{
		grad_weight.zero_();
		return grad_weight;
	}

	if (legacy)
	{
		const int total = C_out * C_in * KERNEL_WIDTH * KERNEL_HEIGHT;
		const int blocks = (total + 255) / 256;
		conv2d_wgrad_kernel_v1<<<
			blocks,
			256,
			0,
			at::cuda::getCurrentCUDAStream()>>>(
			grad_output.data_ptr<float>(),
			input.data_ptr<float>(),
			grad_weight.data_ptr<float>(),
			N,
			C_in,
			C_out,
			H,
			W,
			H_out,
			W_out);
	}
	else
	{
		// one block per (co, ci)
		conv2d_wgrad_kernel<<<
			C_out * C_in,
			256,
			0,
			at::cuda::getCurrentCUDAStream()>>>(
			grad_output.data_ptr<float>(),
			input.data_ptr<float>(),
			grad_weight.data_ptr<float>(),
			N,
			C_in,
			C_out,
			H,
			W,
			H_out,
			W_out);
	}
	C10_CUDA_KERNEL_LAUNCH_CHECK();
	return grad_weight;
}

torch::Tensor my_conv_wgrad(torch::Tensor grad_output, torch::Tensor input)
{
	return conv_wgrad(grad_output, input, false);
}

torch::Tensor my_conv_wgrad_v1(torch::Tensor grad_output, torch::Tensor input)
{
	return conv_wgrad(grad_output, input, true);
}