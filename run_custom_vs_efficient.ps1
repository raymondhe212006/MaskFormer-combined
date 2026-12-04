# Correctness of the custom attention kernel against SDPA efficient on the pu, pufree_sec (sector) and pufree toy
# configs, with time and memory, for the whole step and for the attention kernel alone. flex (BlockMask creation
# included in its time and memory) is measured next to both; the correctness verdict is about custom only.
#
# Per variant, two runs:
#   model   profiling\equiv_cb.py: same weights, same real batch, whole model forward + loss + backward with SDPA
#           efficient vs custom. Compares loss terms, outputs, attention masks and gradients; times the full step and
#           records its peak GPU memory.
#   kernel  profiling\attncmp_cb.py: captures q/k/v/mask/dout of every decoder attention (q_ca, kv_ca, q_sa) in one
#           training step, replays each call through both kernels against an exact float64 reference (fwd + bwd), and
#           records the kernel-only time and peak memory.
#
# Usage:
#   .\run_custom_vs_efficient.ps1                                  # all three variants, data in .\data
#   .\run_custom_vs_efficient.ps1 -Variant pu
#   .\run_custom_vs_efficient.ps1 -CorrectnessOnly                 # no time / memory measurement, no flex
#   .\run_custom_vs_efficient.ps1 -DataDir "$PWD\custom_attention\sample_data" -Batches 1
#   .\run_custom_vs_efficient.ps1 -Ckpt after_epoch4.ckpt -Variant pufree     # checkpoint in profiling\out\ckpt
#   .\run_custom_vs_efficient.ps1 -SecDataDir D:\toy\pufree_sec               # sector parquet files for pufree_sec
# Without -SecDataDir, pufree_sec runs on -DataDir with max_nodes raised from 16384 to 32768, because full events
# (~21k hits) would all be filtered out. That tests the sector model setup (128 queries), not sector-sized events.
# Output: profiling\out\equiv_<variant>_{model,kernel}.{log,json}, profiling\out\equiv_summary.txt
# Exit code 0 only if everything ran and passed.
param(
  [string]$DataDir = "",
  [string]$SecDataDir = "",    # parquet folder with sector events, used for pufree_sec only
  [ValidateSet("pu", "pufree_sec", "pufree")][string[]]$Variant = @("pu", "pufree_sec", "pufree"),
  [ValidateSet("model", "kernel")][string[]]$Passes = @("model", "kernel"),
  [int]$Batches = 2,          # model pass: training batches compared
  [int]$Iters = 5,            # timed iterations (both passes)
  [switch]$CorrectnessOnly,   # skip all time / memory measurement and the flex runs
  [int]$BatchSize = 0,        # 0 = as in the config
  [string]$Ckpt = "",
  [double]$KernelTol = 2e-2,  # kernel pass: max relative error vs float64
  [string]$Kernel = "custom_attention_host.cu",
  [string]$DevelImage = "pytorch/pytorch:2.10.0-cuda13.0-cudnn9-devel"
)

$flex = "1"
$kernelBackends = "custom,custom_bf16,efficient,flex,flex+bm"
if ($CorrectnessOnly) {
  $Iters = 0
  $flex = "0"
  $kernelBackends = "custom,custom_bf16,efficient"
}

$root = $PSScriptRoot
$out = "$root\profiling\out"
if (-not $DataDir) { $DataDir = "$root\data" }
if (-not (Test-Path $DataDir)) { throw "data folder not found: $DataDir" }
$DataDir = (Resolve-Path $DataDir).Path
if ($SecDataDir) { $SecDataDir = (Resolve-Path $SecDataDir -ErrorAction Stop).Path }
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force $out | Out-Null

# ---- custom kernel build (the project image has no nvcc; cached, rebuilt only when the sources change)
$stem = [IO.Path]::GetFileNameWithoutExtension($Kernel)
$extName = "hca_$stem"
$build = "$out\custom_attn_build_$stem"
New-Item -ItemType Directory -Force $build | Out-Null
docker run --rm --gpus all -e HOME=/tmp -e PYTHONUNBUFFERED=1 `
  -v "${root}\hepattn:/hepattn" -v "${root}\profiling:/prof_cb" -v "${build}:/build" `
  $DevelImage `
  bash -c "command -v nvcc >/dev/null || { echo 'nvcc not found - use a -devel image (-DevelImage)'; exit 2; }; python3 -m venv --without-pip --system-site-packages /tmp/venv && . /tmp/venv/bin/activate && python -m pip install -q ninja && python -u /prof_cb/build_custom_attn.py $extName $Kernel /build"
if ($LASTEXITCODE -ne 0) { throw "kernel build failed" }

function Invoke-Pass($v, $pass, $callback, $envs) {
  $json = "$out\equiv_${v}_${pass}.json"
  $log = "$out\equiv_${v}_${pass}.log"
  Remove-Item $json -ErrorAction SilentlyContinue   # never report a stale result
  $extra = @()
  if ($BatchSize -gt 0) { $extra += "--data.batch_size", "$BatchSize" }
  $data = $DataDir
  if ($v -eq "pufree_sec") {
    if ($SecDataDir) { $data = $SecDataDir }
    else {
      $extra += "--data.max_nodes", "32768"
      "NOTE: pufree_sec without -SecDataDir: using $data with max_nodes 32768 (not sector-sized events)"
    }
  }
  $steps = [Math]::Max($Batches, 10)   # OneCycleLR needs pct_start*steps > 1; the callbacks stop the run early
  "== $v : $pass pass (log: $log)"
  docker run --rm --gpus all --ipc=host `
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e EARLY_STOP_STRICT=0 `
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True `
    @envs `
    -e PYTHONPATH=/hepattn/src:/repo/src:/prof_cb `
    -v "${root}\hepattn:/hepattn" -v "${data}:/toydata" `
    -v "${root}\hgcal-offline-reco-rawhits:/repo" `
    -v "${root}\profiling:/prof_cb" -v "${out}:/prof" -v "${build}:/build" `
    -w /repo hgcal-offline-reco:local `
    python -u src/scripts/train/train_maskformer.py fit --config "configs/toy_rechit_${v}.yaml" `
      --data.data_dir /toydata --data.require_particles true `
      --trainer.logger.init_args.online false `
      --trainer.max_epochs 1 --trainer.limit_train_batches $steps `
      --trainer.limit_val_batches 0 --trainer.num_sanity_val_steps 0 `
      --model.lrs_config.pct_start 0.3 `
      --trainer.callbacks+=$callback @extra 2>&1 | Tee-Object $log |
    Select-String "^\s*\[Equiv\]|^\s*\[AttnCompare\]|Traceback|Error|=>" | ForEach-Object { $_.Line }
  if (-not (Test-Path $json)) {
    "!! $v $pass pass wrote no result; last lines of the log:"
    Get-Content $log -Tail 25
  }
}

foreach ($v in $Variant) {
  $ck = if ($Ckpt) { "/prof/ckpt/$Ckpt" } else { "" }
  if ($Passes -contains "model") {
    Invoke-Pass $v "model" "equiv_cb.Equivalence" @(
      "-e", "EQUIV_EXT=/build/$extName.so", "-e", "EQUIV_JSON=/prof/equiv_${v}_model.json",
      "-e", "EQUIV_BATCHES=$Batches", "-e", "EQUIV_ITERS=$Iters", "-e", "EQUIV_FLEX=$flex", "-e", "EQUIV_CKPT=$ck")
  }
  if ($Passes -contains "kernel") {
    Invoke-Pass $v "kernel" "attncmp_cb.AttnCompare" @(
      "-e", "ATTNCMP_EXT=/build/$extName.so", "-e", "ATTNCMP_JSON=/prof/equiv_${v}_kernel.json",
      "-e", "ATTNCMP_BACKENDS=$kernelBackends", "-e", "ATTNCMP_CALLS=q_ca,kv_ca,q_sa",
      "-e", "ATTNCMP_ITERS=$Iters", "-e", "ATTNCMP_TOL=$KernelTol", "-e", "ATTNCMP_CKPT=$ck")
  }
}

$env:SKIP_MODEL = if ($Passes -contains "model") { "0" } else { "1" }
$env:SKIP_KERNEL = if ($Passes -contains "kernel") { "0" } else { "1" }
python "$root\profiling\equiv_summary.py" $out @Variant | Tee-Object "$out\equiv_summary.txt"
$code = $LASTEXITCODE
Remove-Item Env:SKIP_MODEL, Env:SKIP_KERNEL
exit $code
