# Tests the explanation for the bf16 dq error: backward builds delta = dout . out from the bf16-rounded out.
# Every captured decoder attention call is replayed with the same kernel and the same bf16 inputs, once as it is now
# (custom_bf16) and once with delta from an fp32 out (custom_bf16_fp32delta), both against an exact float64 reference.
# Correctness only (no timing). No kernel file is changed.
#
# Usage:  .\run_delta_test.ps1                      # pu, pufree_sec, pufree
#         .\run_delta_test.ps1 -Variant pufree
# Output: profiling\out\delta_<variant>.{log,json}, profiling\out\delta_summary.txt
param(
  [string]$DataDir = "",
  [ValidateSet("pu", "pufree_sec", "pufree")][string[]]$Variant = @("pu", "pufree_sec", "pufree"),
  [string]$Kernel = "custom_attention_host.cu",
  [string]$DevelImage = "pytorch/pytorch:2.10.0-cuda13.0-cudnn9-devel"
)

$root = $PSScriptRoot
$out = "$root\profiling\out"
if (-not $DataDir) { $DataDir = "$root\data" }
$DataDir = (Resolve-Path $DataDir -ErrorAction Stop).Path
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
$stem = [IO.Path]::GetFileNameWithoutExtension($Kernel)
$extName = "hca_$stem"
$build = "$out\custom_attn_build_$stem"
New-Item -ItemType Directory -Force $build | Out-Null

docker run --rm --gpus all -e HOME=/tmp -e PYTHONUNBUFFERED=1 `
  -v "${root}\hepattn:/hepattn" -v "${root}\profiling:/prof_cb" -v "${build}:/build" `
  $DevelImage `
  bash -c "command -v nvcc >/dev/null || { echo 'nvcc not found - use a -devel image (-DevelImage)'; exit 2; }; python3 -m venv --without-pip --system-site-packages /tmp/venv && . /tmp/venv/bin/activate && python -m pip install -q ninja && python -u /prof_cb/build_custom_attn.py $extName $Kernel /build"
if ($LASTEXITCODE -ne 0) { throw "kernel build failed" }

foreach ($v in $Variant) {
  $json = "$out\delta_${v}.json"
  $log = "$out\delta_${v}.log"
  Remove-Item $json -ErrorAction SilentlyContinue
  $extra = @()
  if ($v -eq "pufree_sec") { $extra += "--data.max_nodes", "32768" }   # local full events exceed the sector limit
  "== $v (log: $log)"
  docker run --rm --gpus all --ipc=host `
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e EARLY_STOP_STRICT=0 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True `
    -e ATTNCMP_EXT=/build/$extName.so -e ATTNCMP_JSON=/prof/delta_${v}.json `
    -e ATTNCMP_BACKENDS=custom,custom_bf16,custom_bf16_fp32delta -e "ATTNCMP_CALLS=q_ca,kv_ca,q_sa" -e ATTNCMP_ITERS=0 `
    -e PYTHONPATH=/hepattn/src:/repo/src:/prof_cb `
    -v "${root}\hepattn:/hepattn" -v "${DataDir}:/toydata" `
    -v "${root}\hgcal-offline-reco-rawhits:/repo" `
    -v "${root}\profiling:/prof_cb" -v "${out}:/prof" -v "${build}:/build" `
    -w /repo hgcal-offline-reco:local `
    python -u src/scripts/train/train_maskformer.py fit --config "configs/toy_rechit_${v}.yaml" `
      --data.data_dir /toydata --data.require_particles true `
      --trainer.logger.init_args.online false `
      --trainer.max_epochs 1 --trainer.limit_train_batches 10 `
      --trainer.limit_val_batches 0 --trainer.num_sanity_val_steps 0 `
      --model.lrs_config.pct_start 0.3 `
      --trainer.callbacks+=attncmp_cb.AttnCompare @extra 2>&1 | Tee-Object $log |
    Select-String "^\s*\[AttnCompare\]|Traceback|Error" | ForEach-Object { $_.Line }
  if (-not (Test-Path $json)) {
    "!! $v wrote no result; last lines of the log:"
    Get-Content $log -Tail 25
  }
}

python "$root\profiling\delta_summary.py" $out @Variant | Tee-Object "$out\delta_summary.txt"
exit $LASTEXITCODE
