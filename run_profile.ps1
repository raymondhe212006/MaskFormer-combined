# Profiles a few training steps of hgcal-offline-reco inside the local Docker image.
# Usage (from anywhere, new PowerShell window):  .\run_profile.ps1 [-BatchSize N]
# Without -BatchSize, data.batch_size comes from the config yaml.
# Settings come from hgcal-offline-reco\configs\base.yaml; only the data paths and short-run
# options below are overridden. Trace + log land in profiling\out\.
param([int]$BatchSize = 0, [string]$Config = "configs/base.yaml")

$root = $PSScriptRoot
$extra = @()
if ($BatchSize -gt 0) { $extra += "--data.batch_size", "$BatchSize" }
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force "$root\profiling\out" | Out-Null

docker run --rm --gpus all --ipc=host `
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e PYTHONPATH=/hepattn/src:/repo/src:/prof_cb `
  -v "$root\hepattn:/hepattn" -v "$root\data:/data" -v "$root\hgcal-offline-reco:/repo" `
  -v "$root\profiling:/prof_cb" -v "$root\profiling\out:/prof" `
  -w /repo hgcal-offline-reco:local `
  python -u src/scripts/train/train_maskformer.py fit --config $Config `
    --data.train_path /data/step3_Taus_E200_n1000_part10.parquet `
    --data.valid_path /data/step3_Taus_E200_n1000_part11.parquet `
    --data.test_path  /data/step3_Taus_E200_n1000_part12.parquet `
    --data.num_workers 0 `
    --trainer.num_sanity_val_steps 0 --trainer.limit_val_batches 0 `
    --trainer.logger.init_args.online false `
    --trainer.max_epochs 1 --trainer.limit_train_batches 200 `
    --trainer.callbacks+=prof_cb.ProfileSteps @extra 2>&1 | Tee-Object "$root\profiling\out\profile.log"
