# Times each stage of a training step (data wait, forward, loss, backward, optimizer, and inside them:
# encoder, decoder layers' q_ca / kv_ca, task heads, matching) to show which step is slowest.
# Usage:  .\run_timing.ps1 -Variant base|sector|pu -Hepattn fast|org -DataDir <host path to the toy set> [-BatchSize N] [-Compiled]
#   default   = eager: torch.compile is undone for encoder/decoder so per-layer hooks work
#   -Compiled = keep compile, only the top-level stages and the loss pieces are timed
#   -Profile  = per-op GPU/CPU time incl. backward ops, plus a Chrome trace (profiling/out/trace.json);
#               combine with eager (default) for readable op names, or -Compiled for fused triton_* kernels
# Output also lands in profiling\out\time_checkpoints_{eager,compiled}.txt
param(
  [Parameter(Mandatory)][ValidateSet("base","sector","pu")][string]$Variant,
  [Parameter(Mandatory)][ValidateSet("fast","org")][string]$Hepattn,
  [Parameter(Mandatory)][string]$DataDir,
  [int]$BatchSize = 0,
  [int]$MaxNodes = 0,
  [string[]]$Extra = @(),   # extra trainer args, e.g. --model.model.init_args.encoder.init_args.attn_kwargs.num_heads 4
  [switch]$Compiled,
  [switch]$Profile   # op-level torch.profiler (prof_cb.ProfileSteps) instead of the stage timer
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

$cb = if ($Profile) { "prof_cb.ProfileSteps" } else { "time_cb.TimeCheckpoints" }
$log = "${root}\profiling\out\time_${Variant}_${Hepattn}.log"
# 12 train steps: TIMECP_SKIP=2 warm-up + TIMECP_STEPS=10 averaged
docker run --rm --gpus all --ipc=host `
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e TIMECP_EAGER=$eager -e TIMECP_SKIP=1 -e TIMECP_STEPS=4 -e PROF_EAGER=$eager -e EARLY_STOP_STRICT=0 `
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
