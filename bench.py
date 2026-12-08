"""Benchmark one custom layer against its torch equivalent.

Shapes default to the real STL-10 training run (batch 64, 3x96x96 input), so
profiles match training:

    maxpool, k=2                        conv, 3x3
    1  64,32,94,94  -> 47x47            1  64,3,96,96   x 32   -> 94x94
    2  64,64,45,45  -> 22x22            2  64,32,47,47  x 64   -> 45x45
    3  64,128,20,20 -> 10x10            3  64,64,22,22  x 128  -> 20x20

    python bench.py maxpool torch
    python bench.py maxpool custom --stage 2
    python bench.py maxpool custom --legacy          # original kernel, for A/B
    python bench.py maxpool custom --backward        # and torch, same shape
    python bench.py conv torch --stage 3
    python bench.py conv custom --shape 8,3,96,96,32   # N,Cin,H,W,Cout
    python bench.py relu custom --backward --stage 2

    relu stages are the shapes relu sees in the CNN (after each conv+bn).
"""

import argparse

import torch
import torch.nn.functional as F

POOL_STAGES = {
    1: (64, 32, 94, 94),
    2: (64, 64, 45, 45),
    3: (64, 128, 20, 20),
}
CONV_STAGES = {
    1: (64, 3, 96, 96, 32),
    2: (64, 32, 47, 47, 64),
    3: (64, 64, 22, 22, 128),
}
RELU_STAGES = {
    1: (64, 32, 94, 94),
    2: (64, 64, 45, 45),
    3: (64, 128, 20, 20),
}


def build(op, stage, shape, k, backward=False):
    if shape is None:
        if op == "maxpool":
            shape = POOL_STAGES[stage]
        elif op == "conv":
            shape = CONV_STAGES[stage]
        else:
            shape = RELU_STAGES[stage]
    else:
        shape = [int(v) for v in shape.split(",")]

    if op == "maxpool":
        n, c, h, w = shape
        out = (h - k) // k + 1
        label = f"{n}x{c}x{h}x{w} -> {out}x{out}"
        x = torch.randn(n, c, h, w, device="cuda")
        if backward:
            # indices are built in main(), where the impl is known
            return (x, torch.randn(n, c, out, out, device="cuda")), label + " backward"
        return (x,), label

    if op == "relu":
        x = torch.randn(*shape, device="cuda")
        label = "x".join(str(v) for v in shape)
        if backward:
            # torch's aten op takes (grad_output, forward output, threshold)
            return (torch.randn_like(x), torch.relu(x)), label + " backward"
        return (x,), label

    n, c, h, w, cout = shape
    out = h - k + 1
    label = f"{n}x{c}x{h}x{w} x {cout}@{k}x{k} -> {out}x{out}"
    x = torch.randn(n, c, h, w, device="cuda")
    weight = torch.randn(cout, c, k, k, device="cuda")
    return (x, weight), label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=["maxpool", "conv", "relu"])
    parser.add_argument("impl", choices=["torch", "custom"])
    parser.add_argument("--stage", type=int, default=1, choices=POOL_STAGES)
    parser.add_argument(
        "--shape",
        default=None,
        help="maxpool/relu: N,C,H,W   conv: N,Cin,H,W,Cout",
    )
    parser.add_argument("--kernel-size", type=int, default=None)
    parser.add_argument(
        "--backward",
        action="store_true",
        help="time the backward kernel instead of the forward one",
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="maxpool forward: time the original kernel instead of the current one",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    k = args.kernel_size or (2 if args.op == "maxpool" else 3)
    if args.op == "conv" and k != 3:
        raise SystemExit("the custom conv is a fixed 3x3 kernel")
    if args.backward and args.op == "conv":
        raise SystemExit("conv has no backward benchmark yet")
    if args.legacy and (args.op != "maxpool" or args.backward):
        raise SystemExit("--legacy only applies to the maxpool forward benchmark")

    tensors, label = build(args.op, args.stage, args.shape, k, args.backward)
    if args.op == "maxpool" and args.backward:
        x, g = tensors
        if args.impl == "torch":
            # indices are shared by the whole timed loop; this measures the
            # scatter kernel, not the argmax
            idx = F.max_pool2d(x, k, k, return_indices=True)[1]
            fwd = lambda g_, i_: torch.ops.aten.max_pool2d_with_indices_backward(
                g_, x, [k, k], [k, k], [0, 0], [1, 1], False, i_
            )
        else:
            from my_cnn_ext import my_cnn

            idx = my_cnn.my_maxpool_with_indices(x, k, -1)[1]
            fwd = lambda g_, i_: my_cnn.my_maxpool_backward(
                g_, i_, x.shape[2], x.shape[3]
            )
        run = lambda: fwd(g, idx)
    else:
        if args.impl == "torch":
            if args.op == "maxpool":
                fwd = F.max_pool2d
            elif args.op == "conv":
                fwd = F.conv2d
            elif args.backward:
                fwd = lambda g, y: torch.ops.aten.threshold_backward(g, y, 0.0)
            else:
                fwd = F.relu
        else:
            # only the custom path needs the extension, so torch never pays the build
            from my_cnn_ext import my_cnn

            if args.op == "maxpool":
                fwd = my_cnn.my_maxpool_v1 if args.legacy else my_cnn.my_maxpool
            elif args.op == "conv":
                fwd = my_cnn.my_convolution
            elif args.backward:
                fwd = my_cnn.my_relu_backward
            else:
                fwd = my_cnn.my_relu

        if args.op == "maxpool":
            run = lambda: fwd(tensors[0], k)
        else:
            run = lambda: fwd(*tensors)

    for i in range(args.warmup):
        print(f"Warmup run {i}")
        run()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for i in range(args.iters):
        print(f"Run {i}")
        run()
    end.record()
    torch.cuda.synchronize()
    us = start.elapsed_time(end) / args.iters * 1000
    line = f"{args.impl} {args.op} {label}: {us:.1f} us/iter"
    if args.op == "relu":
        # pure bandwidth kernel: fwd reads x writes y, bwd reads g and y writes dx
        elements = (3 if args.backward else 2) * tensors[-1].numel() * 4
        line += f" ({elements / 1e9 / (us * 1e-6):.0f} GB/s)"
    print(line)


if __name__ == "__main__":
    main()
