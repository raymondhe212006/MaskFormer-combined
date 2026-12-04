# attention_backward_softmax_slow vs attention_backward_softmax (correctness + speed). Needs a -devel image (nvcc).
# Usage: .\run_softmax_bwd_test.ps1 [-Image pytorch/pytorch:2.10.0-cuda13.0-cudnn9-devel]
param([string]$Image = "pytorch/pytorch:2.10.0-cuda13.0-cudnn9-devel")
$root = $PSScriptRoot
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force "$root\profiling\out\softmax_bwd_build" | Out-Null
docker run --rm --gpus all --ipc=host `
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e BUILD_DIR=/build -e HEADER_DIR=/models `
  -v "${root}\hepattn\src\hepattn\models:/models" `
  -v "${root}\custom_attention\bench:/t" `
  -v "${root}\profiling\out\softmax_bwd_build:/build" `
  -w /t $Image `
  bash -c "python3 -m venv --without-pip --system-site-packages /tmp/venv && . /tmp/venv/bin/activate && python -m pip install -q ninja && python -u softmax_bwd_test.py"
