#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>
#include <torch/extension.h>

// Kept for A/B benchmarking: one scalar element per thread.
__global__ void relu_kernel_v1(
	const float *__restrict__ x,
	float *__restrict__ y,
	const int64_t n)
{
	const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
	if (i < n)
	{
		y[i] = x[i] > 0.0f ? x[i] : 0.0f;
	}
}

__global__ void relu_backward_kernel_v1(
	const float *__restrict__ grad_output,
	const float *__restrict__ output,
	float *__restrict__ grad_input,
	const int64_t n)
{
	const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
	if (i < n)
	{
		// forward output carries the same mask as the input: out > 0 == x > 0
		grad_input[i] = output[i] > 0.0f ? grad_output[i] : 0.0f;
	}
}

// float4 per thread: 4x fewer memory instructions, same bytes moved. The last
// thread whose four elements cross n falls back to a scalar tail.
__global__ void relu_kernel(
	const float *__restrict__ x,
	float *__restrict__ y,
	const int64_t n)
{
	const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
	const int64_t start = i * 4;
	if (start + 4 <= n)
	{
		const float4 xx = reinterpret_cast<const float4 *>(x)[i];
		float4 yy;
		yy.x = xx.x > 0.0f ? xx.x : 0.0f;
		yy.y = xx.y > 0.0f ? xx.y : 0.0f;
		yy.z = xx.z > 0.0f ? xx.z : 0.0f;
		yy.w = xx.w > 0.0f ? xx.w : 0.0f;
		reinterpret_cast<float4 *>(y)[i] = yy;
	}
	else if (start < n)
	{
		for (int64_t j = start; j < n; ++j)
		{
			y[j] = x[j] > 0.0f ? x[j] : 0.0f;
		}
	}
}

__global__ void relu_backward_kernel(
	const float *__restrict__ grad_output,
	const float *__restrict__ output,
	float *__restrict__ grad_input,
	const int64_t n)
{
	const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
	const int64_t start = i * 4;
	if (start + 4 <= n)
	{
		const float4 g = reinterpret_cast<const float4 *>(grad_output)[i];
		const float4 y = reinterpret_cast<const float4 *>(output)[i];
		float4 dx;
		dx.x = y.x > 0.0f ? g.x : 0.0f;
		dx.y = y.y > 0.0f ? g.y : 0.0f;
		dx.z = y.z > 0.0f ? g.z : 0.0f;
		dx.w = y.w > 0.0f ? g.w : 0.0f;
		reinterpret_cast<float4 *>(grad_input)[i] = dx;
	}
	else if (start < n)
	{
		for (int64_t j = start; j < n; ++j)
		{
			grad_input[j] = output[j] > 0.0f ? grad_output[j] : 0.0f;
		}
	}
}

// float4 loads need 16-byte alignment. Contiguous views can start at an odd
// float offset, so fall back to the scalar kernel rather than crash.
static bool aligned16(const float *p)
{
	return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

static torch::Tensor relu_forward(torch::Tensor input, const bool legacy)
{
	TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
	TORCH_CHECK(
		input.scalar_type() == torch::kFloat32,
		"only float32 is supported");
	TORCH_CHECK(input.is_contiguous(), "input must be contiguous");

	torch::Tensor output = torch::empty_like(input);

	const int64_t n = input.numel();
	if (n == 0)
	{
		return output;
	}

	const int threads = 256;
	const bool vec =
		!legacy && aligned16(input.data_ptr<float>()) &&
		aligned16(output.data_ptr<float>());
	const int64_t elems = vec ? (n + 3) / 4 : n;
	const int64_t blocks = (elems + threads - 1) / threads;
	if (vec)
	{
		relu_kernel<<<
			static_cast<unsigned int>(blocks),
			threads,
			0,
			at::cuda::getCurrentCUDAStream()>>>(
			input.data_ptr<float>(), output.data_ptr<float>(), n);
	}
	else
	{
		relu_kernel_v1<<<
			static_cast<unsigned int>(blocks),
			threads,
			0,
			at::cuda::getCurrentCUDAStream()>>>(
			input.data_ptr<float>(), output.data_ptr<float>(), n);
	}
	C10_CUDA_KERNEL_LAUNCH_CHECK();
	return output;
}

static torch::Tensor relu_backward(
	torch::Tensor grad_output,
	torch::Tensor output,
	const bool legacy)
{
	TORCH_CHECK(
		grad_output.is_cuda() && output.is_cuda(),
		"all tensors must be CUDA tensors");
	TORCH_CHECK(
		grad_output.scalar_type() == torch::kFloat32 &&
			output.scalar_type() == torch::kFloat32,
		"only float32 is supported");
	TORCH_CHECK(
		grad_output.is_contiguous() && output.is_contiguous(),
		"tensors must be contiguous");
	TORCH_CHECK(
		grad_output.numel() == output.numel(),
		"grad_output and output must have the same number of elements");

	torch::Tensor grad_input = torch::empty_like(grad_output);

	const int64_t n = grad_output.numel();
	if (n == 0)
	{
		return grad_input;
	}

	const int threads = 256;
	const bool vec =
		!legacy && aligned16(grad_output.data_ptr<float>()) &&
		aligned16(output.data_ptr<float>()) &&
		aligned16(grad_input.data_ptr<float>());
	const int64_t elems = vec ? (n + 3) / 4 : n;
	const int64_t blocks = (elems + threads - 1) / threads;
	if (vec)
	{
		relu_backward_kernel<<<
			static_cast<unsigned int>(blocks),
			threads,
			0,
			at::cuda::getCurrentCUDAStream()>>>(
			grad_output.data_ptr<float>(),
			output.data_ptr<float>(),
			grad_input.data_ptr<float>(),
			n);
	}
	else
	{
		relu_backward_kernel_v1<<<
			static_cast<unsigned int>(blocks),
			threads,
			0,
			at::cuda::getCurrentCUDAStream()>>>(
			grad_output.data_ptr<float>(),
			output.data_ptr<float>(),
			grad_input.data_ptr<float>(),
			n);
	}
	C10_CUDA_KERNEL_LAUNCH_CHECK();
	return grad_input;
}

torch::Tensor my_relu(torch::Tensor input)
{
	return relu_forward(input, false);
}

torch::Tensor my_relu_v1(torch::Tensor input)
{
	return relu_forward(input, true);
}

torch::Tensor my_relu_backward(torch::Tensor grad_output, torch::Tensor output)
{
	return relu_backward(grad_output, output, false);
}

torch::Tensor my_relu_backward_v1(
	torch::Tensor grad_output,
	torch::Tensor output)
{
	return relu_backward(grad_output, output, true);
}
