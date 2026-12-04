from pathlib import Path
import os

from torch.utils.cpp_extension import load

_SOURCE_DIR = Path(__file__).resolve().parent

# Serialise nvcc: parallel jobs on this box get OOM-killed, and a killed build
# leaves a stale lock that makes every later import hang forever.
os.environ.setdefault("MAX_JOBS", "1")

my_cnn = load(
    name="my_cnn",
    sources=[
        str(_SOURCE_DIR / "layers" / "cuda" / "conv.cu"),
        str(_SOURCE_DIR / "layers" / "cuda" / "relu.cu"),
        str(_SOURCE_DIR / "layers" / "cuda" / "maxpool.cu"),
        str(_SOURCE_DIR / "layers" / "bindings.cpp"),
    ],
    extra_cuda_cflags=["-O3"],
    verbose=True
)
