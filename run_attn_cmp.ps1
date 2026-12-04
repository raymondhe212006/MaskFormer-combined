# Tests a custom attention kernel (default custom_attention_kernels_org.cu) against flex, SDPA-efficient and SDPA-math
# on REAL decoder inputs: one training step of the pufree / pu toy config captures q/k/v, masks and the upstream
# gradient of every decoder cross-attention (q_ca and kv_ca), then each backend replays them (fwd + bwd) and is
# compared to an exact float64 reference (profiling\attncmp_cb.py).
#
# Step 1 builds the kernel in a CUDA devel image (the project image has no nvcc), cached in
#        profiling\out\custom_attn_build_<kernel name>; only rebuilt when the .cu changes.
# Step 2 runs the training step in hgcal-offline-reco:local and loads that build.
#
# Usage:  .\run_attn_cmp.ps1 [-Variant pufree,pu] [-DataDir <dir>] [-Ckpt after_epoch4.ckpt]
#   -DataDir   parquet folder used for every variant (default: .\data)
#   -Kernel    .cu file in hepattn\src\hepattn\models (default custom_attention_kernels_org.cu)
#   -Ckpt      weights from profiling\out\ckpt (those were trained on pufree; a shape mismatch on pu is reported and
#              the initial weights are used). Without it the masks come from an untrained model.
#   -Batch     capture on this batch (default 0); -Layers "all" or "0,3"; -Iters timing iterations (0 = none)
#   -Backends  comma list from custom,custom_merged,efficient,flex,flex+bm,math
# Output: console + profiling\out\attn_cmp_<variant>.log
param(
  [string]$DataDir = "",
  [ValidateSet("pufree","pu")][string[]]$Variant = @("pufree","pu"),
  [string]$Kernel = "custom_attention_kernels_org.cu",
  [string]$DevelImage = "pytorch/pytorch:2.10.0-cuda13.0-cudnn9-devel",
  [string]$Ckpt = "",
  [int]$Batch = 0,
  [int]$BatchSize = 0,
  [string]$Layers = "all",
  [string]$Backends = "custom,custom_merged,efficient,flex,flex+bm,math",
  [int]$Iters = 3,
  [double]$Tol = 2e-2
)

$root = $PSScriptRoot
if (-not $DataDir) { $DataDir = "$root\data" }
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
if (-not (Test-Path "$root\hepattn\src\hepattn\models\$Kernel")) { throw "missing hepattn\src\hepattn\models\$Kernel" }
$stem = [IO.Path]::GetFileNameWithoutExtension($Kernel)
$ext = "hca_$stem"
$build = "$root\profiling\out\custom_attn_build_$stem"
New-Item -ItemType Directory -Force $build | Out-Null

# ---- step 1: build the extension
docker run --rm --gpus all `
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 `
  -v "${root}\hepattn:/hepattn" -v "${root}\profiling:/prof_cb" -v "${build}:/build" `
  $DevelImage `
  bash -c "command -v nvcc >/dev/null || { echo 'nvcc not found - use a -devel image (-DevelImage)'; exit 2; }; python3 -m venv --without-pip --system-site-packages /tmp/venv && . /tmp/venv/bin/activate && python -m pip install -q ninja && python -u /prof_cb/build_custom_attn.py $ext $Kernel /build"
if ($LASTEXITCODE -ne 0) { throw "kernel build failed" }

# ---- step 2: capture + compare, per variant
$cfgs = @{ pufree = "configs/toy_rechit_pufree.yaml"; pu = "configs/toy_rechit_pu.yaml" }
foreach ($v in $Variant) {
  $data = $DataDir
  if (-not (Test-Path $data)) { throw "data folder not found: $data" }
  $log = "$root\profiling\out\attn_cmp_${v}.log"
  $extra = @()
  if ($BatchSize -gt 0) { $extra += "--data.batch_size", "$BatchSize" }
  $steps = [Math]::Max($Batch + 1, 10)   # OneCycleLR needs pct_start*steps > 1; the callback stops right after the capture
  "== kernel $Kernel, variant $v, data $data" | Tee-Object $log
  docker run --rm --gpus all --ipc=host `
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e EARLY_STOP_STRICT=0 `
    -e ATTNCMP_EXT=/build/$ext.so -e ATTNCMP_BATCH=$Batch -e ATTNCMP_LAYERS=$Layers -e ATTNCMP_BACKENDS=$Backends `
    -e ATTNCMP_ITERS=$Iters -e ATTNCMP_TOL=$Tol `
    $(if ($Ckpt) { "-e", "ATTNCMP_CKPT=/prof/ckpt/$Ckpt" }) `
    -e PYTHONPATH=/hepattn/src:/repo/src:/prof_cb `
    -v "${root}\hepattn:/hepattn" -v "${data}:/toydata" `
    -v "${root}\hgcal-offline-reco-rawhits:/repo" `
    -v "${root}\profiling:/prof_cb" -v "${root}\profiling\out:/prof" -v "${build}:/build" `
    -w /repo hgcal-offline-reco:local `
    python -u src/scripts/train/train_maskformer.py fit --config $cfgs[$v] `
      --data.data_dir /toydata --data.require_particles true `
      --trainer.logger.init_args.online false `
      --trainer.max_epochs 1 --trainer.limit_train_batches $steps `
      --trainer.limit_val_batches 0 --trainer.num_sanity_val_steps 0 `
      --model.lrs_config.pct_start 0.3 `
      --trainer.callbacks+=attncmp_cb.AttnCompare @extra 2>&1 | Tee-Object -Append $log
}
