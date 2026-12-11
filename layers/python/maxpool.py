import torch
import torch.nn as nn

from my_cnn_ext import my_cnn


class MaxPool2dFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kernel_size, stride):
        x = x.contiguous()
        # stride=None means stride = kernel_size
        stride = kernel_size if stride is None else stride
        out = my_cnn.my_maxpool(x, kernel_size, stride)
        ctx.save_for_backward(x)
        ctx.kernel_size = kernel_size
        ctx.stride = stride
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return (
            my_cnn.my_maxpool_backward(
                grad_output.contiguous(), x, ctx.kernel_size, ctx.stride
            ),
            None,
            None,
        )


class CustomMaxPool2d(nn.Module):
    def __init__(self, kernel_size, stride=None):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        return MaxPool2dFunction.apply(x, self.kernel_size, self.stride)
