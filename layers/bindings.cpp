#include <torch/extension.h>

torch::Tensor my_convolution(torch::Tensor input, torch::Tensor weight);
torch::Tensor my_conv_wgrad(torch::Tensor grad_output, torch::Tensor input);
torch::Tensor my_conv_wgrad_v1(torch::Tensor grad_output, torch::Tensor input);
torch::Tensor my_relu(torch::Tensor input);
torch::Tensor my_relu_v1(torch::Tensor input);
torch::Tensor my_relu_backward(torch::Tensor grad_output, torch::Tensor output);
torch::Tensor my_relu_backward_v1(
	torch::Tensor grad_output,
	torch::Tensor output);
torch::Tensor my_maxpool(
	torch::Tensor input,
	const int kernel_size,
	int stride);
torch::Tensor my_maxpool_v1(
	torch::Tensor input,
	const int kernel_size,
	int stride);
std::tuple<torch::Tensor, torch::Tensor> my_maxpool_with_indices(
	torch::Tensor input,
	const int kernel_size,
	int stride);
torch::Tensor my_maxpool_backward(
	torch::Tensor grad_output,
	torch::Tensor indices,
	const int H,
	const int W);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
	m.def("my_convolution", &my_convolution, "3x3 conv, padding=0");
	m.def(
		"my_conv_wgrad",
		&my_conv_wgrad,
		"3x3 conv weight gradient (block reduction)",
		py::arg("grad_output"),
		py::arg("input"));
	m.def(
		"my_conv_wgrad_v1",
		&my_conv_wgrad_v1,
		"3x3 conv weight gradient, naive kernel (benchmark only)",
		py::arg("grad_output"),
		py::arg("input"));
	m.def("my_relu", &my_relu, "ReLU (float4)");
	m.def("my_relu_v1", &my_relu_v1, "ReLU, scalar kernel (benchmark only)");
	m.def("my_relu_backward", &my_relu_backward, "ReLU backward (float4)");
	m.def(
		"my_relu_backward_v1",
		&my_relu_backward_v1,
		"ReLU backward, scalar kernel (benchmark only)");
	m.def(
		"my_maxpool",
		&my_maxpool,
		"MaxPool2d",
		py::arg("input"),
		py::arg("kernel_size"),
		py::arg("stride") = -1);
	m.def(
		"my_maxpool_v1",
		&my_maxpool_v1,
		"MaxPool2d, original kernel (benchmark only)",
		py::arg("input"),
		py::arg("kernel_size"),
		py::arg("stride") = -1);
	m.def(
		"my_maxpool_with_indices",
		&my_maxpool_with_indices,
		"MaxPool2d returning int32 argmax offsets",
		py::arg("input"),
		py::arg("kernel_size"),
		py::arg("stride") = -1);
	m.def(
		"my_maxpool_backward",
		&my_maxpool_backward,
		"MaxPool2d backward",
		py::arg("grad_output"),
		py::arg("indices"),
		py::arg("H"),
		py::arg("W"));
}
