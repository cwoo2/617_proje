#!/usr/bin/env bash
# Profile one custom layer against its torch equivalent, one at a time.
# NEVER run two ncu processes at once: each keeps a device-memory snapshot
# for replay, and two contexts on a 6 GB card is how you OOM the machine.
#
#   ./profile.sh                    # maxpool, stage 1
#   OP=conv ./profile.sh
#   OP=conv STAGE=3 ./profile.sh    # smallest, good for a first check
set -euo pipefail
cd "$(dirname "$0")"

# Absolute paths ONLY. Do not export /usr/local/cuda/bin on PATH: the profiled
# python would then rebuild the extension with that nvcc (13.3 here), which
# fails on torch's headers, and it looks like "ncu found no kernels".
NCU=/usr/local/cuda/bin/ncu
NSYS=/usr/local/cuda/bin/nsys
PY=.venv/bin/python
OUT=test_outputs
OP=${OP:-maxpool}
STAGE=${STAGE:-1}
mkdir -p "$OUT"

case "$OP" in
	maxpool)
		torch_kn=(-k "${TORCH_KN:-regex:max_pool_forward_nchw}")
		custom_kn=(-k regex:maxpool_kernel)
		torch_extra=()
		# one thread per output pixel, one kernel; profile warmup 0 so ncu
		# never replays a launch from the timed loop (which would inflate us/iter)
		torch_skip=0 torch_count=1
		;;
	conv)
		# cuDNN launches 2 kernels (stage 1: computeOffsets + implicit precomp
		# GEMM) or 4 (stages 2-3: winograd data/filter/GEMM/output). There is no
		# single name to filter, so skip the two randn kernels and capture up to
		# 4. Keep this inside warmup: ncu profiling a timed launch inflates us/iter.
		torch_kn=()
		custom_kn=(-k regex:conv2d_kernel)
		torch_extra=()
		torch_skip=2 torch_count=4
		;;
	*)
		echo "OP must be maxpool or conv" >&2
		exit 1
		;;
esac

# SHAPE overrides the real per-stage shapes from bench.py (5 values for conv).
shape_args=(--stage "$STAGE")
if [ -n "${SHAPE:-}" ]; then shape_args=(--shape "$SHAPE"); fi
k_args=()
if [ -n "${K:-}" ]; then k_args=(--kernel-size "$K"); fi

# Build outside the profiler, so compile time (and compile errors) never show
# up as an empty profile.
echo "building extension..."
"$PY" -c "import my_cnn_ext"

# ncu/nsys pipe the app's stdout, so Python block-buffers it.
export PYTHONUNBUFFERED=1

"$NCU" "${torch_kn[@]}" --target-processes application-only \
	--launch-skip "$torch_skip" --launch-count "$torch_count" --set full \
	-o "$OUT/${OP}_torch_s$STAGE" --force-overwrite \
	"$PY" bench.py "$OP" torch "${shape_args[@]}" "${k_args[@]}" "${torch_extra[@]}"

"$NCU" "${custom_kn[@]}" --target-processes application-only \
	--launch-skip 0 --launch-count 1 --set full \
	-o "$OUT/${OP}_custom_s$STAGE" --force-overwrite \
	"$PY" bench.py "$OP" custom "${shape_args[@]}" "${k_args[@]}"

# Optional: nsys currently hangs here at its own "--start-agent" step, so it is
# opt-in. See PROFILING.md. The ncu reports above are the useful part.
if [ "${WITH_NSYS:-0}" = "1" ]; then
	"$NSYS" profile -t cuda --stats=true -o "$OUT/${OP}_nsys" --force-overwrite=true \
		"$PY" bench.py "$OP" custom "${shape_args[@]}" "${k_args[@]}" \
		--warmup 2 --iters 10
fi

echo
echo "reports in $OUT"
echo "compare:  $NCU --import $OUT/${OP}_torch_s$STAGE.ncu-rep --page details"
echo "          or open both in ncu-ui"
