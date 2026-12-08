#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

__global__ void relu_kernel(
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

__global__ void relu_backward_kernel(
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

torch::Tensor my_relu(torch::Tensor input)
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
	const int64_t blocks = (n + threads - 1) / threads;
	relu_kernel<<<
		static_cast<unsigned int>(blocks),
		threads,
		0,
		at::cuda::getCurrentCUDAStream()>>>(
		input.data_ptr<float>(), output.data_ptr<float>(), n);
	C10_CUDA_KERNEL_LAUNCH_CHECK();
	return output;
}

torch::Tensor my_relu_backward(torch::Tensor grad_output, torch::Tensor output)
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
	const int64_t blocks = (n + threads - 1) / threads;
	relu_backward_kernel<<<
		static_cast<unsigned int>(blocks),
		threads,
		0,
		at::cuda::getCurrentCUDAStream()>>>(
		grad_output.data_ptr<float>(),
		output.data_ptr<float>(),
		grad_input.data_ptr<float>(),
		n);
	C10_CUDA_KERNEL_LAUNCH_CHECK();
	return grad_input;
}
