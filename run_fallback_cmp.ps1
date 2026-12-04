# Does the decoder's "attend everywhere" fallback (unmask_all_false) matter for accuracy?
# Trains the same short run twice (same seed, data and schedule), with validation on:
#   all  = unchanged: a query whose attention mask is empty attends to every hit
#   one  = such a query attends to a single hit (hit 0) instead, so it gets ~no information from the hits
# then prints a side-by-side table of the per-epoch losses/metrics.
# Usage:  .\run_fallback_cmp.ps1 -Variant base -Hepattn fast -DataDir "$PWD\data" [-Epochs 4] [-BatchesPerEpoch 300] [-ValBatches 50] [-Mode both|all|one]
# Output: profiling\out\fallback_all.jsonl, fallback_one.jsonl, fallback_<mode>.log   (old fallback_* files are overwritten)
# Time:   about (Epochs * BatchesPerEpoch * 2 s) per mode plus validation, so ~40 min per mode with the defaults.
param(
  [Parameter(Mandatory)][ValidateSet("base","sector","pu")][string]$Variant,
  [Parameter(Mandatory)][ValidateSet("fast","org")][string]$Hepattn,
  [Parameter(Mandatory)][string]$DataDir,
  [int]$Epochs = 4,
  [int]$BatchesPerEpoch = 300,
  [int]$ValBatches = 50,
  [ValidateSet("both","all","one")][string]$Mode = "both",
  [string]$Resume = "",   # resume ONE mode from a checkpoint, path under hgcal-offline-reco-rawhits\logs, e.g. toy_rechit_pufree_20261112-T033303/ckpts/epoch=000-val_loss=13.74997.ckpt  (needs -Mode all|one and the same -Epochs)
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

if ($Resume -and $Mode -eq "both") { throw "-Resume needs -Mode all or -Mode one" }
$modes = if ($Mode -eq "both") { @("all", "one") } else { @($Mode) }
foreach ($m in $modes) {
  if (-not $Resume) { Remove-Item "$root\profiling\out\fallback_$m.jsonl" -ErrorAction SilentlyContinue }   # when resuming, keep the epochs already logged
  $resumeArgs = if ($Resume) { @("--ckpt_path", "/repo/logs/$Resume") } else { @() }
  $log = "${root}\profiling\out\fallback_$m.log"
  Write-Host "=== fallback mode: $m ==="
  docker run --rm --gpus all --ipc=host `
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e FALLBACK_MODE=$m `
    -e PYTHONPATH=/${hepDir}/src:/repo/src:/prof_cb `
    -v "${root}\${hepDir}:/${hepDir}" -v "${DataDir}:/toydata" `
    -v "${root}\hgcal-offline-reco-rawhits:/repo" `
    -v "${root}\profiling:/prof_cb" -v "${root}\profiling\out:/prof" `
    -w /repo hgcal-offline-reco:local `
    python -u src/scripts/train/train_maskformer.py fit --config $cfg `
      --data.data_dir /toydata --data.require_particles true `
      --trainer.logger.init_args.online false `
      --trainer.max_epochs $Epochs --trainer.limit_train_batches $BatchesPerEpoch `
      --trainer.limit_val_batches $ValBatches --trainer.num_sanity_val_steps 0 `
      --model.lrs_config.pct_start 0.3 `
      --trainer.callbacks+=fallback_cb.FallbackMode @resumeArgs @extra 2>&1 | Tee-Object -Append $log
}

if ($modes.Count -eq 2) { python "$root\profiling\compare_fallback.py" "$root\profiling\out" }
