# Runs a toy-calorimeter rechit training from hgcal-offline-reco-rawhits in the local Docker image,
# against either hepattn (fast) or hepattn_org (original).
# Usage:  .\run_toy.ps1 -Variant base|sector|pu -Hepattn fast|org -DataDir <host path to the toy set> [-Steps N] [-BatchSize N]
#   base   = configs/toy_rechit_pufree.yaml      (full events, ~44 min/epoch)
#   sector = configs/toy_rechit_pufree_sec.yaml  (120 deg sectors, ~25 min/epoch)
#   pu     = configs/toy_rechit_pu.yaml          (pileup, memory-pressure case)
# -Steps N caps train batches per epoch (smoke test / profiling); omit for a full epoch.
param(
  [Parameter(Mandatory)][ValidateSet("base","sector","pu")][string]$Variant,
  [Parameter(Mandatory)][ValidateSet("fast","org")][string]$Hepattn,
  [Parameter(Mandatory)][string]$DataDir,
  [int]$Steps = 0,
  [int]$BatchSize = 0,
  [int]$MaxNodes = 0   # override data.max_nodes (e.g. 32768 to run the sector config on full-event stand-in data)
)

$root = $PSScriptRoot
$cfg = @{ base = "configs/toy_rechit_pufree.yaml"; sector = "configs/toy_rechit_pufree_sec.yaml"; pu = "configs/toy_rechit_pu.yaml" }[$Variant]
$hepDir = if ($Hepattn -eq "fast") { "hepattn" } else { "hepattn_org" }
$extra = @()
if ($Steps -gt 0) { $extra += "--trainer.limit_train_batches", "$Steps", "--trainer.limit_val_batches", "0", "--trainer.num_sanity_val_steps", "0", "--model.lrs_config.pct_start", "0.3" }  # pct_start*Steps must be >1 or OneCycleLR divides by zero
if ($BatchSize -gt 0) { $extra += "--data.batch_size", "$BatchSize" }
if ($MaxNodes -gt 0) { $extra += "--data.max_nodes", "$MaxNodes" }
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force "$root\profiling\out" | Out-Null

$log = "${root}\profiling\out\toy_${Variant}_${Hepattn}.log"
$mounts = @(
  "-v", "${root}\${hepDir}:/${hepDir}",
  "-v", "${DataDir}:/toydata",
  "-v", "${root}\hgcal-offline-reco-rawhits:/repo",
  "-v", "${root}\profiling\out:/prof"
)

# Which hepattn is actually imported, and is it the padded-SDPA ("fast") attention?
if (-not (Test-Path "${root}\${hepDir}\src\hepattn\__init__.py")) { throw "missing ${root}\${hepDir}\src\hepattn\__init__.py" }
"== hepattn variant requested: $Hepattn" | Tee-Object $log
"== host path mounted at /${hepDir}: ${root}\${hepDir}\src\hepattn\__init__.py" | Tee-Object -Append $log
docker run --rm -e PYTHONPATH=/${hepDir}/src $mounts hgcal-offline-reco:local python -c "import hepattn,pathlib;a=pathlib.Path(hepattn.__file__).parent/'models'/'attention.py';print('== hepattn imported from',hepattn.__file__);print('== fast attention (sdpa_kernel + padding):','sdpa_kernel' in a.read_text())" 2>&1 | Tee-Object -Append $log

docker run --rm --gpus all --ipc=host `
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e EARLY_STOP_STRICT=$(if ($Steps -gt 0) {'0'} else {'1'}) -e PYTHONPATH=/${hepDir}/src:/repo/src `
  $mounts `
  -w /repo hgcal-offline-reco:local `
  python -u src/scripts/train/train_maskformer.py fit --config $cfg `
    --data.data_dir /toydata --data.require_particles true `
    --trainer.logger.init_args.online false `
    --trainer.max_epochs 1 @extra 2>&1 | Tee-Object -Append $log
