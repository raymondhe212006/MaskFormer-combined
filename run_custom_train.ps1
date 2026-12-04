# Short training run to check that a YAML with attn_type: custom really trains on the custom CUDA kernel.
# The backend is NOT switched by the script: the YAML decides. profiling\verify_custom_cb.py loads the prebuilt kernel,
# counts the kernel calls of every step and prints PASS / FAIL.
#
# Usage:  .\run_custom_train.ps1                                   # 100 steps, configs/toy_rechit_pufree.yaml
#         .\run_custom_train.ps1 -Steps 20 -Config configs/toy_rechit_pu.yaml
# Output: profiling\out\custom_train.log
param(
  [string]$DataDir = "",
  [int]$Steps = 100,
  [string]$Config = "configs/toy_rechit_pufree.yaml",
  [int]$MaxNodes = 0,          # 0 = as in the YAML (sector configs: 32768, see below)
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

# ---- kernel build (the project image has no nvcc; cached, rebuilt only when the sources change)
docker run --rm --gpus all -e HOME=/tmp -e PYTHONUNBUFFERED=1 `
  -v "${root}\hepattn:/hepattn" -v "${root}\profiling:/prof_cb" -v "${build}:/build" `
  $DevelImage `
  bash -c "command -v nvcc >/dev/null || { echo 'nvcc not found - use a -devel image (-DevelImage)'; exit 2; }; python3 -m venv --without-pip --system-site-packages /tmp/venv && . /tmp/venv/bin/activate && python -m pip install -q ninja && python -u /prof_cb/build_custom_attn.py $extName $Kernel /build"
if ($LASTEXITCODE -ne 0) { throw "kernel build failed" }

# sector configs cap events at 16384 hits, which would filter out every full event (~21k hits) of the local data
if ($MaxNodes -eq 0 -and $Config -like "*_sec*") { $MaxNodes = 32768 }
$extra = @()
if ($MaxNodes -gt 0) { $extra += "--data.max_nodes", "$MaxNodes"; "NOTE: data.max_nodes set to $MaxNodes" }

# ---- training with the YAML as it is
$log = "$out\custom_train.log"
docker run --rm --gpus all --ipc=host `
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e EARLY_STOP_STRICT=0 -e VERIFY_EXT=/build/$extName.so `
  -e PYTHONPATH=/hepattn/src:/repo/src:/prof_cb `
  -v "${root}\hepattn:/hepattn" -v "${DataDir}:/toydata" `
  -v "${root}\hgcal-offline-reco-rawhits:/repo" `
  -v "${root}\profiling:/prof_cb" -v "${build}:/build" `
  -w /repo hgcal-offline-reco:local `
  python -u src/scripts/train/train_maskformer.py fit --config $Config `
    --data.data_dir /toydata --data.require_particles true `
    --trainer.logger.init_args.online false `
    --trainer.max_epochs 1 --trainer.limit_train_batches $Steps `
    --trainer.limit_val_batches 0 --trainer.num_sanity_val_steps 0 `
    --model.lrs_config.pct_start 0.3 `
    --trainer.callbacks+=verify_custom_cb.VerifyCustom @extra 2>&1 | Tee-Object $log |
  Select-String "\[Verify\]|Traceback|Error" | ForEach-Object { $_.Line }

if (Select-String -Path $log -Pattern "\[Verify\] PASS" -Quiet) { exit 0 }
"`n!! no PASS; last lines of $log :"
Get-Content $log -Tail 25
exit 1
