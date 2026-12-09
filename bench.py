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
    python bench.py conv torch --backward --stage 3   # conv backward = wgrad
    python bench.py conv custom --backward --legacy   # naive wgrad, for A/B
    python bench.py relu custom --backward --stage 2

    relu stages are the shapes relu sees in the CNN (after each conv+bn).
    maxpool and relu see the same shapes, so they share STAGES below.
"""

import argparse

import torch
import torch.nn.functional as F

STAGES = {
    1: (64, 32, 94, 94),
    2: (64, 64, 45, 45),
    3: (64, 128, 20, 20),
}
CONV_STAGES = {
    1: (64, 3, 96, 96, 32),
    2: (64, 32, 47, 47, 64),
    3: (64, 64, 22, 22, 128),
}


def make_run(op, impl, stage, shape, k, backward, legacy):
    """Build the tensors and a zero-arg callable that runs one iteration.

    Returns (run, label, numel). numel is only used for relu's GB/s figure.
    """
    # only the custom path needs the extension, so torch never pays the build
    my_cnn = None
    if impl == "custom":
        from my_cnn_ext import my_cnn

    if shape is None:
        shape = CONV_STAGES[stage] if op == "conv" else STAGES[stage]
    else:
        shape = [int(v) for v in shape.split(",")]

    if op == "maxpool":
        n, c, h, w = shape
        out = (h - k) // k + 1
        label = f"{n}x{c}x{h}x{w} -> {out}x{out}"
        x = torch.randn(n, c, h, w, device="cuda")
        if backward:
            g = torch.randn(n, c, out, out, device="cuda")
            if impl == "torch":
                # indices are shared by the whole timed loop; this measures
                # the scatter kernel, not the argmax
                idx = F.max_pool2d(x, k, k, return_indices=True)[1]
                run = lambda: torch.ops.aten.max_pool2d_with_indices_backward(
                    g, x, [k, k], [k, k], [0, 0], [1, 1], False, idx
                )
            else:
                idx = my_cnn.my_maxpool_with_indices(x, k, -1)[1]
                run = lambda: my_cnn.my_maxpool_backward(g, idx, h, w)
            return run, label + " backward", 0
        if impl == "torch":
            return lambda: F.max_pool2d(x, k), label, 0
        fwd = my_cnn.my_maxpool_v1 if legacy else my_cnn.my_maxpool
        return lambda: fwd(x, k), label, 0

    if op == "relu":
        x = torch.randn(*shape, device="cuda")
        label = "x".join(str(v) for v in shape)
        if backward:
            g = torch.randn_like(x)
            y = torch.relu(x)  # torch's aten op takes (grad_output, output, threshold)
            if impl == "torch":
                run = lambda: torch.ops.aten.threshold_backward(g, y, 0.0)
            else:
                fwd = my_cnn.my_relu_backward_v1 if legacy else my_cnn.my_relu_backward
                run = lambda: fwd(g, y)
            return run, label + " backward", x.numel()
        if impl == "torch":
            return lambda: F.relu(x), label, x.numel()
        fwd = my_cnn.my_relu_v1 if legacy else my_cnn.my_relu
        return lambda: fwd(x), label, x.numel()

    n, c, h, w, cout = shape
    out = h - k + 1
    label = f"{n}x{c}x{h}x{w} x {cout}@{k}x{k} -> {out}x{out}"
    x = torch.randn(n, c, h, w, device="cuda")
    weight = torch.randn(cout, c, k, k, device="cuda")
    if backward:
        # conv backward here means the weight gradient only (wgrad); the
        # torch baseline computes just that too, so the numbers compare.
        g = torch.randn(n, cout, out, out, device="cuda")
        if impl == "torch":
            run = lambda: torch.nn.grad.conv2d_weight(x, weight.shape, g)
        else:
            fwd = my_cnn.my_conv_wgrad_v1 if legacy else my_cnn.my_conv_wgrad
            run = lambda: fwd(g, x)
        return run, label + " backward (wgrad)", 0
    if impl == "torch":
        return lambda: F.conv2d(x, weight), label, 0
    return lambda: my_cnn.my_convolution(x, weight), label, 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=["maxpool", "conv", "relu"])
    parser.add_argument("impl", choices=["torch", "custom"])
    parser.add_argument("--stage", type=int, default=1, choices=STAGES)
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
        help="time the original kernel instead of the current one (conv: backward only)",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    k = args.kernel_size or (2 if args.op == "maxpool" else 3)
    if args.op == "conv" and k != 3:
        raise SystemExit("the custom conv is a fixed 3x3 kernel")
    if args.legacy and (
        (args.op == "conv" and not args.backward)
        or (args.op == "maxpool" and args.backward)
    ):
        raise SystemExit("no legacy kernel for that op")

    run, label, numel = make_run(
        args.op, args.impl, args.stage, args.shape, k, args.backward, args.legacy
    )

    for _ in range(args.warmup):
        run()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.iters):
        run()
    end.record()
    torch.cuda.synchronize()
    us = start.elapsed_time(end) / args.iters * 1000
    line = f"{args.impl} {args.op} {label}: {us:.1f} us/iter"
    if args.op == "relu":
        # pure bandwidth kernel: fwd reads x writes y, bwd reads g and y writes dx
        elements = (3 if args.backward else 2) * numel * 4
        line += f" ({elements / 1e9 / (us * 1e-6):.0f} GB/s)"
    print(line)


if __name__ == "__main__":
    main()
