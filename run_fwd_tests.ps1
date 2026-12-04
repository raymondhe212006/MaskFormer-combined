# Forward-only test suite for the custom CUDA attention kernel (hgcal-offline-reco\test_custom_attention_fwd.py).
# The extension is JIT-built from hepattn\src\hepattn\models\custom_attention_host.cu (+ .cuh), so the image needs nvcc:
# use a -devel image (the default hgcal-offline-reco:local is a runtime image). The build cache is kept in
# profiling\out\custom_attn_build_fwd_tests, so only the first run compiles.
#
# Usage:  .\run_fwd_tests.ps1 [-Quick] [-Only A,C] [-Filter bf16] [-Fuzz 500] [-Seed 3] [-SelfCheck]
#   -Quick      40 fuzz cases instead of 200
#   -Only       comma separated groups (A dtype x head dim, B shapes, C masks, D layouts, E numerics, F special,
#               G errors, H wrapper, I fuzz)
#   -SelfCheck  CPU-only check of the test's own reference (no kernel)
# Output: console + profiling\out\fwd_tests.log
param(
  [string]$Image = "pytorch/pytorch:2.10.0-cuda13.0-cudnn9-devel",
  [switch]$Quick,
  [string]$Only = "",
  [string]$Filter = "",
  [int]$Fuzz = -1,
  [int]$Seed = 0,
  [switch]$SelfCheck
)

$root = $PSScriptRoot
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
$build = "$root\profiling\out\custom_attn_build_fwd_tests"
New-Item -ItemType Directory -Force $build | Out-Null

$args_ = @()
if ($Quick) { $args_ += "--quick" }
if ($Only) { $args_ += "--only", $Only }
if ($Filter) { $args_ += "--filter", $Filter }
if ($Fuzz -ge 0) { $args_ += "--fuzz", "$Fuzz" }
if ($Seed -ne 0) { $args_ += "--seed", "$Seed" }
if ($SelfCheck) { $args_ += "--selfcheck" }
$flags = $args_ -join " "

$log = "$root\profiling\out\fwd_tests.log"
docker run --rm --gpus all --ipc=host `
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e CUSTOM_ATTN_BUILD_DIR=/build -e CUSTOM_ATTN_VERBOSE=1 `
  -e CUSTOM_ATTN_PATH=/hepattn/src/hepattn/models/custom_attention.py `
  -v "${root}\hepattn:/hepattn" `
  -v "${root}\hgcal-offline-reco\test_custom_attention_fwd.py:/t/test_custom_attention_fwd.py" `
  -v "${build}:/build" `
  -w /t $Image `
  bash -c "command -v nvcc >/dev/null || { echo 'nvcc not found in this image - use a -devel image (-Image ...)'; exit 2; }; python3 -m venv --without-pip --system-site-packages /tmp/venv && . /tmp/venv/bin/activate && python -m pip install -q ninja && python -u test_custom_attention_fwd.py $flags" 2>&1 | Tee-Object $log
