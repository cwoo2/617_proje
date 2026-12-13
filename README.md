# CNN From Scratch Using CUDA

## Summary

In this project, my goal is to implement the computationally heavy operations of a convolutional neural network from scratch using CUDA and compare the performance of my implementations against PyTorch's CUDA-enabled implementations. I don't expect to match or beat their implementations, but I plan on using Nsight Compute to see why theirs is faster.

## Requirements

- NVIDIA GPU with a compatible driver (developed on a GTX 1660 Ti; any CUDA-capable GPU works)
- CUDA toolkit (`nvcc`) — used to JIT-build the custom extension
- `ninja` build tool (system package or `pip install ninja`)
- Python 3.14 venv with PyTorch (versions used here):
  - `torch` 2.9.1+cu130 and `torchvision` 0.24.1+cu130 — CUDA builds; follow pytorch.org's selector for your driver/CUDA combination
- Profiling only: NVIDIA Nsight Compute (`ncu`, e.g. the `/usr/local/cuda/bin/ncu` referenced in `profile.sh` — edit the `NCU`/`NSYS` variables at the top of the script if yours lives elsewhere). Do **not** put that directory on `PATH`: the extension build would pick up its newer `nvcc` and fail against PyTorch's headers.
- Optional, only for figures/slides/notebook execution (not needed to train or profile): `matplotlib`, `python-pptx`, `jupyter`/`nbconvert`

## Dataset

Training uses [STL-10](https://ai.stanford.edu/~acoates/stl10/), an image-classification benchmark with 10 classes of 96x96 color images. The labeled split contains 5,000 training images and 8,000 test images; the dataset also provides an unlabeled split. This project trains and evaluates on the labeled splits. The script downloads the dataset to `./data` by default if needed.

## Training

Run from the repository root with Python, PyTorch (CUDA-enabled), and torchvision installed:

```bash
python train_stl10.py                 # PyTorch layers (default)
python train_stl10.py --custom        # custom CUDA kernels
```

The custom model uses this project's CUDA kernels and requires a CUDA-capable GPU and CUDA toolkit. The default model runs on CUDA when available, otherwise on CPU. The model weights are saved to `stl10_cnn.pt` in the current directory (`stl10_cnn_custom.pt` with `--custom`).

Available options:

| Option | Default | Description |
|---|---:|---|
| `--custom` | off | Use the custom-kernel model instead of the PyTorch-layer model |
| `--data-dir` | `./data` | Dataset download/storage directory |
| `--epochs` | `10` | Number of training epochs |
| `--batch-size` | `64` | Batch size for training and evaluation |
| `--lr` | `0.001` | Adam learning rate |
| `--workers` | `2` | Data-loader worker processes |
| `--seed` | `0` | Random seed |

Each run also writes per-epoch train/test metrics to `results/{library,custom}_seed{seed}.csv` (plot with `plot_learning_curves.py`).

## Profiling

`profile.sh` profiles one operation at a time against its PyTorch equivalent with Nsight Compute (`--set full`, first warmup launch only, so replay never inflates the timed loop). It builds the extension outside the profiler first, then runs torch and custom sequentially — **never run two `ncu` processes at once** (each holds replay snapshots; on a 6 GB card that can OOM). Reports land in `test_outputs/` as `{op}_{torch,custom}_s{stage}[_bwd].ncu-rep`.

| Variable | Default | Meaning |
|---|---|---|
| `OP` | `maxpool` | `maxpool`, `conv`, or `relu` |
| `STAGE` | `1` | Real CNN stage (1–3; stage 1 is the biggest tensor) |
| `BACKWARD` | `0` | `1` profiles the backward pass (conv: weight gradient) |
| `SHAPE` | — | Override shape `N,C,H,W` (conv: `N,Cin,H,W,Cout`) |
| `K` | — | Kernel size override |
| `WITH_NSYS` | `0` | `1` also runs an `nsys` profile (opt-in; `nsys` is known to hang on some setups) |

```bash
./profile.sh                              # maxpool forward, stage 1
OP=conv ./profile.sh                      # conv forward, stage 1
OP=conv BACKWARD=1 ./profile.sh           # conv weight gradient vs torch
OP=relu BACKWARD=1 ./profile.sh           # relu backward
OP=maxpool BACKWARD=1 ./profile.sh        # maxpool backward
```

View a report either way:

```bash
/usr/local/cuda/bin/ncu --import test_outputs/maxpool_custom_s1.ncu-rep --page details
ncu-ui test_outputs/maxpool_custom_s1.ncu-rep test_outputs/maxpool_torch_s1.ncu-rep
```

Per-kernel timings without the profiler: `python bench.py <op> <torch|custom> [--stage N] [--backward] [--legacy]`. Detailed findings live in the `*_log.txt` files.
