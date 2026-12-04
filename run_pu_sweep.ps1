# Memory-limit + speed sweep of the custom attention kernel at the pu decoder shape (1536 queries x 65536 nodes),
# over head dims and (doubling) batch sizes until OOM. See custom_attention\bench\pu_sweep.py.
# The extension is JIT-built, so this needs a -devel image (nvcc); the build cache is kept in profiling\out\custom_attn_build.
# Usage:  .\run_pu_sweep.ps1 [-Dims 8,16,4,32] [-Dtypes bf16,fp32] [-MaxBatch 256] [-Heads 16] [-Image <devel img>]
# Output: console + profiling\out\pu_sweep.log
param(
  [string]$Image = "pytorch/pytorch:2.10.0-cuda13.0-cudnn9-devel",
  [string]$Dims = "8,16,4,32",
  [string]$Dtypes = "bf16,fp32",
  [int]$MaxBatch = 256,
  [int]$Heads = 16,
  [int]$Iters = 5
)

$root = $PSScriptRoot
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force "$root\profiling\out\custom_attn_build" | Out-Null

docker run --rm --gpus all --ipc=host `
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e CUSTOM_ATTN_BUILD_DIR=/build `
  -e CUSTOM_ATTN_PATH=/hepattn/src/hepattn/models/custom_attention.py `
  -v "${root}\hepattn:/hepattn" `
  -v "${root}\custom_attention\bench\pu_sweep.py:/t/pu_sweep.py" `
  -v "${root}\profiling\out\custom_attn_build:/build" `
  -w /t $Image `
  bash -c "command -v nvcc >/dev/null || { echo 'nvcc not found - use a -devel base image (-Image ...)'; exit 2; }; python3 -m venv --without-pip --system-site-packages /tmp/venv && . /tmp/venv/bin/activate && python -m pip install -q ninja && python -u pu_sweep.py --dims $Dims --dtypes $Dtypes --max-batch $MaxBatch --heads $Heads --iters $Iters" 2>&1 | Tee-Object "$root\profiling\out\pu_sweep.log"
