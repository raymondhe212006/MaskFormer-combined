# Prints GPU memory (allocated + peak) after each stage of a training step (encoder, each decoder layer's
# cross-attention, task heads, loss, backward, optimizer) to show where memory peaks.
# Usage:  .\run_memcheck.ps1 -Variant base|sector|pu -Hepattn fast|org -DataDir <host path to the toy set> [-BatchSize N] [-Compiled]
#   default   = eager: torch.compile is undone for encoder/decoder so per-layer hooks work
#   -Compiled = keep compile, only forward/loss/backward/optimizer checkpoints
# Output also lands in profiling\out\mem_checkpoints_{eager,compiled}.txt
param(
  [Parameter(Mandatory)][ValidateSet("base","sector","pu")][string]$Variant,
  [Parameter(Mandatory)][ValidateSet("fast","org")][string]$Hepattn,
  [Parameter(Mandatory)][string]$DataDir,
  [int]$BatchSize = 0,
  [int]$MaxNodes = 0,
  [string[]]$Extra = @(),   # extra trainer args, e.g. --model.model.init_args.encoder.init_args.attn_kwargs.num_heads 4
  [switch]$Compiled
)

$root = $PSScriptRoot
$cfg = @{ base = "configs/toy_rechit_pufree.yaml"; sector = "configs/toy_rechit_pufree_sec.yaml"; pu = "configs/toy_rechit_pu.yaml" }[$Variant]
$hepDir = if ($Hepattn -eq "fast") { "hepattn" } else { "hepattn_org" }
$eager = if ($Compiled) { "0" } else { "1" }
$extra = @() + $Extra
if ($BatchSize -gt 0) { $extra += "--data.batch_size", "$BatchSize" }
if ($MaxNodes -gt 0) { $extra += "--data.max_nodes", "$MaxNodes" }
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force "$root\profiling\out" | Out-Null

$cb = "mem_cb.MemCheckpoints"
$log = "${root}\profiling\out\mem_${Variant}_${Hepattn}.log"
# 6 train steps: first is warm-up, MEMCP_STEPS=3 recorded
docker run --rm --gpus all --ipc=host `
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e MEMCP_EAGER=$eager -e MEMCP_STEPS=3 -e EARLY_STOP_STRICT=0 `
  -e PYTHONPATH=/${hepDir}/src:/repo/src:/prof_cb `
  -v "${root}\${hepDir}:/${hepDir}" -v "${DataDir}:/toydata" `
  -v "${root}\hgcal-offline-reco-rawhits:/repo" `
  -v "${root}\profiling:/prof_cb" -v "${root}\profiling\out:/prof" `
  -w /repo hgcal-offline-reco:local `
  python -u src/scripts/train/train_maskformer.py fit --config $cfg `
    --data.data_dir /toydata --data.require_particles true `
    --trainer.logger.init_args.online false `
    --trainer.max_epochs 1 --trainer.limit_train_batches 6 `
    --trainer.limit_val_batches 0 --trainer.num_sanity_val_steps 0 `
    --model.lrs_config.pct_start 0.3 `
    --trainer.callbacks+=$cb @extra 2>&1 | Tee-Object $log
