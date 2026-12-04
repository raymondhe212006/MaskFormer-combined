# Test suite for the flex block-skip decoder (hepattn\src\hepattn\models\skip_decoder.py).
#   units : module-level tests, no data needed (profiling\skip_suite_units.py):
#           Attention torch vs flex (head dim 8/16), decoder layer incl. the transposed block mask, non-multiple sizes,
#           batch independence, empty-row behaviour.
#   model : real batch + checkpoint through the full model (profiling\skip_suite_cb.py): torch vs flex outputs, losses and
#           gradients, then timing and peak memory per backend and tile size.
# Usage:
#   .\run_skip_suite.ps1 -Stage units
#   .\run_skip_suite.ps1 -Stage model -DataDir "$PWD\data" -Ckpt after_epoch4.ckpt
#   .\run_skip_suite.ps1 -Stage all   -DataDir "$PWD\data" -Ckpt after_epoch4.ckpt
#   -Tiles 16x64,128x128   tile sizes to test (query x hit)
#   -ModelStages compare,perf   which end-to-end stages to run (default both)
#   -BatchSize N           data.batch_size override (default: the config's)
# Logs: profiling\out\skip_suite_units.log, profiling\out\skip_suite_model.log (+ skip_suite_model.txt)
# The config must use the skip decoder (configs\toy_rechit_pufree.yaml does).
param(
  [ValidateSet("units","model","all")][string]$Stage = "all",
  [string]$DataDir = "",
  [string]$Ckpt = "after_epoch4.ckpt",      # file in profiling\out\ckpt
  [string[]]$Tiles = @("128x128"),          # 16x64 is rejected by flex; 64x64 / 128x64 are flaky in the backward (see units log)
  [string[]]$ModelStages = @("layers","compare","perf"),
  [int]$BatchSize = 0,
  [string]$Config = "configs/toy_rechit_pufree.yaml",
  [int]$Iters = 5
)

$root = $PSScriptRoot
$hepDir = "hepattn"   # the skip decoder only exists in the fast fork
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force "$root\profiling\out" | Out-Null
$overall = 0

if ($Stage -in @("units", "all")) {
  $log = "$root\profiling\out\skip_suite_units.log"
  docker run --rm --gpus all --ipc=host `
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 `
    -e PYTHONPATH=/${hepDir}/src:/prof_cb `
    -v "${root}\${hepDir}:/${hepDir}" -v "${root}\profiling:/prof_cb" `
    -w /prof_cb hgcal-offline-reco:local `
    python -u skip_suite_units.py --tiles @Tiles 2>&1 | Tee-Object $log
  if ($LASTEXITCODE -ne 0) { $overall = 1 }
}

if ($Stage -in @("model", "all")) {
  if (-not $DataDir) { throw "-DataDir is required for the model stage" }
  $extra = @()
  if ($BatchSize -gt 0) { $extra += "--data.batch_size", "$BatchSize" }
  $log = "$root\profiling\out\skip_suite_model.log"
  $ckptEnv = if ($Ckpt) { @("-e", "SUITE_CKPT=/prof/ckpt/$Ckpt") } else { @() }
  docker run --rm --gpus all --ipc=host `
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e EARLY_STOP_STRICT=0 `
    -e SUITE_STAGES=$($ModelStages -join ",") -e SUITE_TILES=$($Tiles -join ",") -e SUITE_ITERS=$Iters `
    @ckptEnv `
    -e PYTHONPATH=/${hepDir}/src:/repo/src:/prof_cb `
    -v "${root}\${hepDir}:/${hepDir}" -v "${DataDir}:/toydata" `
    -v "${root}\hgcal-offline-reco-rawhits:/repo" `
    -v "${root}\profiling:/prof_cb" -v "${root}\profiling\out:/prof" `
    -w /repo hgcal-offline-reco:local `
    python -u src/scripts/train/train_maskformer.py fit --config $Config `
      --data.data_dir /toydata --data.require_particles true `
      --trainer.logger.init_args.online false `
      --trainer.max_epochs 1 --trainer.limit_train_batches 2 `
      --trainer.limit_val_batches 0 --trainer.num_sanity_val_steps 0 `
      --model.lrs_config.pct_start 0.3 `
      --trainer.callbacks+=skip_suite_cb.SkipSuite @extra 2>&1 | Tee-Object $log
  if ($LASTEXITCODE -ne 0) { $overall = 1 }
}

"`n== suite finished (exit $overall). Search the logs for FAIL / ERROR:"
"   Select-String -Path profiling\out\skip_suite_*.log -Pattern 'FAIL|ERROR'"
exit $overall
