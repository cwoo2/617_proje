"""Benchmark one custom layer against its torch equivalent.

Shapes default to the real STL-10 training run (batch 64, 3x96x96 input), so
profiles match training:

    maxpool, k=2                        conv, 3x3
    1  64,32,94,94  -> 47x47            1  64,3,96,96   x 32   -> 94x94
    2  64,64,45,45  -> 22x22            2  64,32,47,47  x 64   -> 45x45
    3  64,128,20,20 -> 10x10            3  64,64,22,22  x 128  -> 20x20

    python bench.py maxpool torch
    python bench.py maxpool custom --stage 2
    python bench.py conv torch --stage 3
    python bench.py conv custom --shape 8,3,96,96,32   # N,Cin,H,W,Cout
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


def build(op, stage, shape, k):
    if shape is None:
        shape = POOL_STAGES[stage] if op == "maxpool" else CONV_STAGES[stage]
    else:
        shape = [int(v) for v in shape.split(",")]

    if op == "maxpool":
        n, c, h, w = shape
        out = (h - k) // k + 1
        label = f"{n}x{c}x{h}x{w} -> {out}x{out}"
        return (torch.randn(n, c, h, w, device="cuda"),), label

    n, c, h, w, cout = shape
    out = h - k + 1
    label = f"{n}x{c}x{h}x{w} x {cout}@{k}x{k} -> {out}x{out}"
    x = torch.randn(n, c, h, w, device="cuda")
    weight = torch.randn(cout, c, k, k, device="cuda")
    return (x, weight), label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=["maxpool", "conv"])
    parser.add_argument("impl", choices=["torch", "custom"])
    parser.add_argument("--stage", type=int, default=1, choices=POOL_STAGES)
    parser.add_argument(
        "--shape",
        default=None,
        help="maxpool: N,C,H,W   conv: N,Cin,H,W,Cout",
    )
    parser.add_argument("--kernel-size", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    k = args.kernel_size or (2 if args.op == "maxpool" else 3)
    if args.op == "conv" and k != 3:
        raise SystemExit("the custom conv is a fixed 3x3 kernel")

    tensors, label = build(args.op, args.stage, args.shape, k)
    if args.impl == "torch":
        fwd = F.max_pool2d if args.op == "maxpool" else F.conv2d
    else:
        # only the custom path needs the extension, so torch never pays the build
        from my_cnn_ext import my_cnn

        fwd = my_cnn.my_maxpool if args.op == "maxpool" else my_cnn.my_convolution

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
    print(f"{args.impl} {args.op} {label}: {start.elapsed_time(end) / args.iters * 1000:.1f} us/iter")


if __name__ == "__main__":
    main()
