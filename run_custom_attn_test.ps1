# Builds and tests the custom CUDA attention kernel (hepattn/models/custom_attention.py).
# The extension is JIT-compiled, so the image needs nvcc: the default hgcal-offline-reco:local is a
# *runtime* image without it. Use a -devel image, e.g.
#   .\run_custom_attn_test.ps1 -Image pytorch/pytorch:2.10.0-cuda13.0-cudnn9-devel
# The test only needs torch, so a plain devel image is enough. The build cache is kept in
# profiling\out\custom_attn_build so only the first run compiles.
# Usage:  .\run_custom_attn_test.ps1 [-Image <img>] [-Bench]
param(
  [string]$Image = "hgcal-offline-reco:local",
  [switch]$Bench,
  [switch]$Bm,
  [switch]$Cmp,
  [switch]$CmpPu
)

$root = $PSScriptRoot
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force "$root\profiling\out\custom_attn_build" | Out-Null
$flag = if ($CmpPu) { "--cmp-pu" } elseif ($Cmp) { "--cmp" } elseif ($Bm) { "--bm" } elseif ($Bench) { "--bench" } else { "" }

docker run --rm --gpus all --ipc=host `
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e CUSTOM_ATTN_BUILD_DIR=/build -e CUSTOM_ATTN_VERBOSE=1 `
  -e CUSTOM_ATTN_PATH=/hepattn/src/hepattn/models/custom_attention.py `
  -v "${root}\hepattn:/hepattn" `
  -v "${root}\hgcal-offline-reco\test_custom_attention.py:/t/test_custom_attention.py" `
  -v "${root}\profiling\out\custom_attn_build:/build" `
  -w /t $Image `
  bash -c "command -v nvcc >/dev/null || { echo 'nvcc not found in this image - use a -devel base image (-Image ...)'; exit 2; }; python3 -m venv --without-pip --system-site-packages /tmp/venv && . /tmp/venv/bin/activate && python -m pip install -q ninja && python -u test_custom_attention.py $flag"
