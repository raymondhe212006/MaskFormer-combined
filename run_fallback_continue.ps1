# Continue BOTH fallback runs (all, one) for more epochs, starting from the weights of the 4-epoch runs.
# Only the weights are loaded: optimizer and LR schedule start fresh (the old one-cycle schedule had ended, and
# resuming it would crash). The LR therefore warms up again, which disturbs the models a little at the start.
# Both modes get the same seed, data and schedule. Logged epochs continue at 5, 6, ...
# Usage:  .\run_fallback_continue.ps1 -Variant base -Hepattn fast -DataDir "$PWD\data" [-Epochs 8] [-BatchesPerEpoch 300]
# Output: profiling\out\fallback_all_cont.jsonl, fallback_one_cont.jsonl (run 1 files are untouched), fallback_<mode>_cont.log
# Time:   about Epochs * BatchesPerEpoch * 2 s per mode plus validation (~80 min per mode with the defaults).
param(
  [Parameter(Mandatory)][ValidateSet("base","sector","pu")][string]$Variant,
  [Parameter(Mandatory)][ValidateSet("fast","org")][string]$Hepattn,
  [Parameter(Mandatory)][string]$DataDir,
  [int]$Epochs = 8,
  [int]$BatchesPerEpoch = 300,
  [int]$ValBatches = 50,
  [int]$StartEpoch = 4,   # epochs already trained in the checkpoints (only shifts the logged epoch numbers)
  [int]$Seed = 43,        # different from run 1 (42) so the same shuffled batches are not replayed
  [string]$CkptAll = "toy_rechit_pufree_20261112-T024108/ckpts/epoch=003-val_loss=10.36220.ckpt",
  [string]$CkptOne = "toy_rechit_pufree_20261112-T083015/ckpts/epoch=003-val_loss=10.61590.ckpt",
  [ValidateSet("both","all","one")][string]$Mode = "both",
  [int]$BatchSize = 0,
  [int]$MaxNodes = 0,
  [string[]]$Extra = @()
)

$root = $PSScriptRoot
$cfg = @{ base = "configs/toy_rechit_pufree.yaml"; sector = "configs/toy_rechit_pufree_sec.yaml"; pu = "configs/toy_rechit_pu.yaml" }[$Variant]
$hepDir = if ($Hepattn -eq "fast") { "hepattn" } else { "hepattn_org" }
$extra = @() + $Extra
if ($BatchSize -gt 0) { $extra += "--data.batch_size", "$BatchSize" }
if ($MaxNodes -gt 0) { $extra += "--data.max_nodes", "$MaxNodes" }
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force "$root\profiling\out" | Out-Null

$ckpts = @{ all = $CkptAll; one = $CkptOne }
$modes = if ($Mode -eq "both") { @("all", "one") } else { @($Mode) }
foreach ($m in $modes) {   # fail before any training if a checkpoint is missing
  if (-not (Test-Path "$root\hgcal-offline-reco-rawhits\logs\$($ckpts[$m])")) { throw "checkpoint for '$m' not found: $($ckpts[$m])" }
}

foreach ($m in $modes) {
  Remove-Item "$root\profiling\out\fallback_${m}_cont.jsonl" -ErrorAction SilentlyContinue
  $log = "${root}\profiling\out\fallback_${m}_cont.log"
  Write-Host "=== continue fallback mode: $m (weights from $($ckpts[$m])) ==="
  docker run --rm --gpus all --ipc=host `
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e FALLBACK_MODE=$m `
    -e FALLBACK_TAG=_cont -e FALLBACK_EPOCH_OFFSET=$StartEpoch -e FALLBACK_INIT_CKPT=/repo/logs/$($ckpts[$m]) `
    -e PYTHONPATH=/${hepDir}/src:/repo/src:/prof_cb `
    -v "${root}\${hepDir}:/${hepDir}" -v "${DataDir}:/toydata" `
    -v "${root}\hgcal-offline-reco-rawhits:/repo" `
    -v "${root}\profiling:/prof_cb" -v "${root}\profiling\out:/prof" `
    -w /repo hgcal-offline-reco:local `
    python -u src/scripts/train/train_maskformer.py fit --config $cfg `
      --data.data_dir /toydata --data.require_particles true `
      --trainer.logger.init_args.online false --seed_everything $Seed `
      --trainer.max_epochs $Epochs --trainer.limit_train_batches $BatchesPerEpoch `
      --trainer.limit_val_batches $ValBatches --trainer.num_sanity_val_steps 0 `
      --model.lrs_config.pct_start 0.3 `
      --trainer.callbacks+=fallback_cb.FallbackMode @extra 2>&1 | Tee-Object $log
}

if ($modes.Count -eq 2) { python "$root\profiling\compare_fallback.py" "$root\profiling\out" _cont }
