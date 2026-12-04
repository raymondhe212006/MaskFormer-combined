# Full comparison suite: custom attention kernel vs SDPA memory-efficient vs flex; speed, memory and correctness in
# fp32, fp16, bf16 and "mixed" (bf16-mixed exactly as training does it), on the full step and on the attention calls alone.
# In the full step the mode applies to decoder + task heads; the encoder stays bf16 (flash attention has no fp32).
# See profiling\suite_cb.py for what each mode means and profiling\suite_summary.py for the pass rules.
#
# Usage:
#   .\run_suite.ps1                                    # all variants, all modes, data in .\data
#   .\run_suite.ps1 -Variant pufree                    # one variant
#   .\run_suite.ps1 -Modes fp32,fp16 -Passes kernel    # some modes, attention calls only
#   .\run_suite.ps1 -Batches 3 -Iters 10
# Output: profiling\out\suite_<variant>_{step,kernel}.{log,json}, profiling\out\suite_summary.txt, profiling\out\suite.csv
# Exit code 0 only if everything ran and custom passed.
param(
  [string]$DataDir = "",
  [string]$SecDataDir = "",    # parquet folder with sector events, used for pufree_sec only
  [ValidateSet("pu", "pufree_sec", "pufree")][string[]]$Variant = @("pu", "pufree_sec", "pufree"),
  [ValidateSet("step", "kernel")][string[]]$Passes = @("step", "kernel"),
  [ValidateSet("fp32", "fp16", "bf16", "mixed")][string[]]$Modes = @("fp32", "fp16", "bf16", "mixed"),
  [int]$Batches = 1,          # full step: training batches compared
  [int]$Iters = 5,            # timed iterations (both passes)
  [ValidateSet("efficient", "custom", "flex")][string[]]$Backends = @("efficient", "custom", "flex"),  # the step pass always adds efficient (reference and limits)
  [string]$Ckpt = "",         # checkpoint in profiling\out\ckpt
  [string]$Kernel = "custom_attention_host.cu",
  [string]$Tag = "",           # output subfolder of profiling\out
  [string]$DevelImage = "pytorch/pytorch:2.10.0-cuda13.0-cudnn9-devel"
)

$root = $PSScriptRoot
$prof = "$root\profiling\out"
$builder = "build_custom_attn.py"
$stepCb = "suite_cb.SuiteStep"
$kernelCb = "suite_cb.SuiteKernel"
$out = if ($Tag) { "$prof\$Tag" } else { $prof }
if (-not $DataDir) { $DataDir = "$root\data" }
if (-not (Test-Path $DataDir)) { throw "data folder not found: $DataDir" }
$DataDir = (Resolve-Path $DataDir).Path
if ($SecDataDir) { $SecDataDir = (Resolve-Path $SecDataDir -ErrorAction Stop).Path }
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force $out | Out-Null

# custom kernel build (the project image has no nvcc; cached, rebuilt only when the sources change)
$stem = [IO.Path]::GetFileNameWithoutExtension($Kernel)
$extName = "hca_$stem"
$build = "$prof\custom_attn_build_$stem"
New-Item -ItemType Directory -Force $build | Out-Null
docker run --rm --gpus all -e HOME=/tmp -e PYTHONUNBUFFERED=1 `
  -v "${root}\hepattn:/hepattn" -v "${root}\profiling:/prof_cb" -v "${build}:/build" `
  $DevelImage `
  bash -c "command -v nvcc >/dev/null || { echo 'nvcc not found - use a -devel image (-DevelImage)'; exit 2; }; python3 -m venv --without-pip --system-site-packages /tmp/venv && . /tmp/venv/bin/activate && python -m pip install -q ninja && python -u /prof_cb/$builder $extName $Kernel /build"
if ($LASTEXITCODE -ne 0) { throw "kernel build failed" }

function Invoke-Pass($v, $pass, $callback, $envs) {
  $json = "$out\suite_${v}_${pass}.json"
  $log = "$out\suite_${v}_${pass}.log"
  Remove-Item $json -ErrorAction SilentlyContinue   # never report a stale result
  $extra = @()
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
  $ckptMount = if ($Ckpt) { @("-v", "${prof}\ckpt:/prof/ckpt") } else { @() }
  docker run --rm --gpus all --ipc=host `
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e EARLY_STOP_STRICT=0 `
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True `
    -e "SUITE_MODES=$($Modes -join ',')" `
    @envs `
    @ckptMount `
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
    Select-String -CaseSensitive "^\s*\[Equiv\]|^\s*\[AttnCompare\]|Traceback|Error:" | ForEach-Object { $_.Line }
  if (-not (Test-Path $json)) {
    "!! $v $pass pass wrote no result; last lines of the log:"
    Get-Content $log -Tail 25
  }
}

foreach ($v in $Variant) {
  $ck = if ($Ckpt) { "/prof/ckpt/$Ckpt" } else { "" }
  if ($Passes -contains "step") {
    Invoke-Pass $v "step" $stepCb @(
      "-e", "EQUIV_EXT=/build/$extName.so", "-e", "EQUIV_JSON=/prof/suite_${v}_step.json",
      "-e", "EQUIV_BATCHES=$Batches", "-e", "EQUIV_ITERS=$Iters", "-e", "EQUIV_CKPT=$ck",
      "-e", "SUITE_BACKENDS=$((@($Backends) + 'efficient' | Select-Object -Unique) -join ',')")
  }
  if ($Passes -contains "kernel") {
    Invoke-Pass $v "kernel" $kernelCb @(
      "-e", "ATTNCMP_EXT=/build/$extName.so", "-e", "SUITE_JSON=/prof/suite_${v}_kernel.json",
      "-e", "ATTNCMP_BACKENDS=$($Backends -join ',')", "-e", "SUITE_BACKENDS=$($Backends -join ',')", "-e", "ATTNCMP_CALLS=q_ca,kv_ca,q_sa",
      "-e", "ATTNCMP_ITERS=$Iters", "-e", "ATTNCMP_CKPT=$ck")
  }
}

$env:SKIP_STEP = if ($Passes -contains "step") { "0" } else { "1" }
$env:SKIP_KERNEL = if ($Passes -contains "kernel") { "0" } else { "1" }
python "$root\profiling\suite_summary.py" $out @Variant | Tee-Object "$out\suite_summary.txt"
$code = $LASTEXITCODE
Remove-Item Env:SKIP_STEP, Env:SKIP_KERNEL
exit $code
