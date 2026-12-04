# Trains for -Epochs full epochs, then measures how many tiles of the decoder q_ca attention mask are empty
# (i.e. skippable by a block-sparse kernel such as flex-attention). Also reports the sparsity with the
# "attend everywhere" fallback rows (decoder unmask_all_false) left out.
# Usage:  .\run_masksparsity.ps1 -Variant base -Hepattn fast -DataDir "$PWD\data" [-Epochs 2] [-BatchesPerEpoch N]
#   -Epochs           epochs to train before measuring (default 2); the measurement runs in epoch -Epochs (0-based)
#   -BatchesPerEpoch  cap batches per epoch to make the run shorter (0 = whole epoch). ~2 s per step at batch size 4.
#   -Measure          how many consecutive batches to measure (default 2)
#   -EveryEpoch       measure after every epoch 1..-Epochs instead of only after the last one
# A checkpoint is saved after every full epoch: profiling\out\ckpt\after_epoch<N>.ckpt (N = 1..-Epochs).
# Output: profiling\out\mask_sparsity.txt (appended) and profiling\out\masksp_<variant>_<hepattn>.log
param(
  [Parameter(Mandatory)][ValidateSet("base","sector","pu")][string]$Variant,
  [Parameter(Mandatory)][ValidateSet("fast","org")][string]$Hepattn,
  [Parameter(Mandatory)][string]$DataDir,
  [int]$Epochs = 2,
  [int]$BatchesPerEpoch = 0,
  [int]$Measure = 2,
  [switch]$EveryEpoch,
  [string]$Ckpt = "",   # e.g. after_epoch4.ckpt (in profiling\out\ckpt): measure these weights, no retraining (use -Epochs 0 -BatchesPerEpoch 20)
  [int]$BatchSize = 0,
  [int]$MaxNodes = 0,
  [string[]]$Extra = @()   # extra trainer args, e.g. --model.model.init_args.encoder.init_args.attn_kwargs.num_heads 4
)

$root = $PSScriptRoot
$cfg = @{ base = "configs/toy_rechit_pufree.yaml"; sector = "configs/toy_rechit_pufree_sec.yaml"; pu = "configs/toy_rechit_pu.yaml" }[$Variant]
$hepDir = if ($Hepattn -eq "fast") { "hepattn" } else { "hepattn_org" }
$extra = @() + $Extra
if ($BatchSize -gt 0) { $extra += "--data.batch_size", "$BatchSize" }
if ($MaxNodes -gt 0) { $extra += "--data.max_nodes", "$MaxNodes" }
if ($BatchesPerEpoch -gt 0) { $extra += "--trainer.limit_train_batches", "$BatchesPerEpoch" }
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force "$root\profiling\out" | Out-Null

$cb = "masksp_cb.MaskSparsity"
$log = "${root}\profiling\out\masksp_${Variant}_${Hepattn}.log"
$maxEpochs = $Epochs + 1   # the extra epoch is only entered to measure, then training stops
docker run --rm --gpus all --ipc=host `
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e EARLY_STOP_STRICT=0 `
  -e MASKSP_EPOCH=$Epochs -e MASKSP_BATCHES=$Measure -e MASKSP_EVERY=$(if ($EveryEpoch) {'1'} else {'0'}) `
  $(if ($Ckpt) { "-e", "MASKSP_CKPT=/prof/ckpt/$Ckpt" }) `
  -e PYTHONPATH=/${hepDir}/src:/repo/src:/prof_cb `
  -v "${root}\${hepDir}:/${hepDir}" -v "${DataDir}:/toydata" `
  -v "${root}\hgcal-offline-reco-rawhits:/repo" `
  -v "${root}\profiling:/prof_cb" -v "${root}\profiling\out:/prof" `
  -w /repo hgcal-offline-reco:local `
  python -u src/scripts/train/train_maskformer.py fit --config $cfg `
    --data.data_dir /toydata --data.require_particles true `
    --trainer.logger.init_args.online false `
    --trainer.max_epochs $maxEpochs `
    --model.lrs_config.pct_start 0.3 `
    --trainer.limit_val_batches 0 --trainer.num_sanity_val_steps 0 `
    --trainer.callbacks+=$cb @extra 2>&1 | Tee-Object $log
