# FORWARD+BACKWARD time and peak-memory benchmark on REAL decoder inputs (pu and pufree):
# original custom kernel vs new custom kernel vs SDPA-efficient vs flex   (profiling\attnbwd_cb.py)
#
# Step 1 builds BOTH kernels in a CUDA devel image (cached in profiling\out\custom_attn_build_<name>, only rebuilt
#        when the sources change).  original: custom_attention_kernels_org.cu   new: custom_attention_host.cu (+ .cuh)
# Step 2 runs one training step in hgcal-offline-reco:local, captures every decoder cross-attention (q_ca and kv_ca)
#        with its upstream gradient, then replays each one fwd+bwd through every backend: correctness vs float64,
#        time (ms) and peak memory (MiB above the inputs), plus per-layer totals.
#
# Usage:  .\run_bwd_bench.ps1 [-Variant pufree,pu] [-DataDir <dir>] [-Ckpt after_epoch4.ckpt] [-Iters 10]
#   -Backends  comma list from custom_org,custom_new,efficient,flex,flex+bm,math (default: custom_org,custom_new,efficient,flex)
# Output: console + profiling\out\bwd_bench_<variant>.log
param(
  [string]$DataDir = "",
  [ValidateSet("pufree","pu")][string[]]$Variant = @("pufree","pu"),
  [string]$OrgKernel = "custom_attention_kernels_org.cu",
  [string]$NewKernel = "custom_attention_host.cu",
  [string]$DevelImage = "pytorch/pytorch:2.10.0-cuda13.0-cudnn9-devel",
  [string]$Ckpt = "",
  [int]$Batch = 0,
  [int]$BatchSize = 0,
  [string]$Layers = "all",
  [string]$Backends = "custom_org,custom_new,efficient,flex",
  [int]$Iters = 10,
  [double]$Tol = 2e-2
)

$root = $PSScriptRoot
if (-not $DataDir) { $DataDir = "$root\data" }
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
$models = "$root\hepattn\src\hepattn\models"
foreach ($k in @($OrgKernel, $NewKernel)) { if (-not (Test-Path "$models\$k")) { throw "missing $models\$k" } }

# ---- step 1: build both extensions
$exts = @{}
foreach ($k in @($OrgKernel, $NewKernel)) {
  $stem = [IO.Path]::GetFileNameWithoutExtension($k)
  $ext = "hca_$stem"
  $build = "$root\profiling\out\custom_attn_build_$stem"
  New-Item -ItemType Directory -Force $build | Out-Null
  $exts[$k] = @{ ext = $ext; build = $build }
  docker run --rm --gpus all `
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 `
    -v "${root}\hepattn:/hepattn" -v "${root}\profiling:/prof_cb" -v "${build}:/build" `
    $DevelImage `
    bash -c "command -v nvcc >/dev/null || { echo 'nvcc not found - use a -devel image (-DevelImage)'; exit 2; }; python3 -m venv --without-pip --system-site-packages /tmp/venv && . /tmp/venv/bin/activate && python -m pip install -q ninja && python -u /prof_cb/build_custom_attn.py $ext $k /build"
  if ($LASTEXITCODE -ne 0) { throw "kernel build failed: $k" }
}
$org = $exts[$OrgKernel]; $new = $exts[$NewKernel]

# ---- step 2: capture + fwd/bwd benchmark, per variant
$cfgs = @{ pufree = "configs/toy_rechit_pufree.yaml"; pu = "configs/toy_rechit_pu.yaml" }
foreach ($v in $Variant) {
  if (-not (Test-Path $DataDir)) { throw "data folder not found: $DataDir" }
  $log = "$root\profiling\out\bwd_bench_${v}.log"
  $extra = @()
  if ($BatchSize -gt 0) { $extra += "--data.batch_size", "$BatchSize" }
  $steps = [Math]::Max($Batch + 1, 10)
  "== backward bench: org=$OrgKernel new=$NewKernel variant=$v data=$DataDir" | Tee-Object $log
  docker run --rm --gpus all --ipc=host `
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e EARLY_STOP_STRICT=0 `
    -e ATTNCMP_EXT=/build_org/$($org.ext).so -e ATTNCMP_EXT2=/build_new/$($new.ext).so `
    -e ATTNCMP_BATCH=$Batch -e ATTNCMP_LAYERS=$Layers -e ATTNCMP_BACKENDS=$Backends `
    -e ATTNCMP_ITERS=$Iters -e ATTNCMP_TOL=$Tol -e ATTNCMP_AUTOCAST=$(if ($env:ATTNCMP_AUTOCAST) { $env:ATTNCMP_AUTOCAST } else { "1" }) `
    $(if ($Ckpt) { "-e", "ATTNCMP_CKPT=/prof/ckpt/$Ckpt" }) `
    -e PYTHONPATH=/hepattn/src:/repo/src:/prof_cb `
    -v "${root}\hepattn:/hepattn" -v "${DataDir}:/toydata" `
    -v "${root}\hgcal-offline-reco-rawhits:/repo" `
    -v "${root}\profiling:/prof_cb" -v "${root}\profiling\out:/prof" `
    -v "$($org.build):/build_org" -v "$($new.build):/build_new" `
    -w /repo hgcal-offline-reco:local `
    python -u src/scripts/train/train_maskformer.py fit --config $cfgs[$v] `
      --data.data_dir /toydata --data.require_particles true `
      --trainer.logger.init_args.online false `
      --trainer.max_epochs 1 --trainer.limit_train_batches $steps `
      --trainer.limit_val_batches 0 --trainer.num_sanity_val_steps 0 `
      --model.lrs_config.pct_start 0.3 `
      --trainer.callbacks+=attnbwd_cb.AttnBwdCompare @extra 2>&1 | Tee-Object -Append $log
}
