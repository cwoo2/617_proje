import torch
import torch.nn as nn

from my_cnn_ext import my_cnn


class ReluFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        out = my_cnn.my_relu(x)
        # the output carries the same >0 mask as the input
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (out,) = ctx.saved_tensors
        return my_cnn.my_relu_backward(grad_output.contiguous(), out)


class CustomReLU(nn.Module):
    def forward(self, x):
        return ReluFunction.apply(x)
