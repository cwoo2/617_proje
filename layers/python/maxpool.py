import torch
import torch.nn as nn

from my_cnn_ext import my_cnn


class MaxPool2dFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kernel_size, stride):
        x = x.contiguous()
        # -1 tells the kernel to use stride = kernel_size
        out, indices = my_cnn.my_maxpool_with_indices(
            x, kernel_size, -1 if stride is None else stride
        )
        ctx.save_for_backward(indices)
        ctx.input_hw = x.shape[-2:]
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        H, W = ctx.input_hw
        return my_cnn.my_maxpool_backward(
            grad_output.contiguous(), indices, H, W
        ), None, None


class CustomMaxPool2d(nn.Module):
    def __init__(self, kernel_size, stride=None):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        return MaxPool2dFunction.apply(x, self.kernel_size, self.stride)
