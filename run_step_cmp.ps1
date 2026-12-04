# FULL training step, flex vs torch (SDPA efficient) vs custom kernel: time and memory of the whole step, of the decoder
# (forward + backward, with its q_ca / kv_ca / q_sa) and of everything else (encoder, loss, optimizer, ...).
#
# For each backend: three runs: one with the stage timer (time_cb.TimeCheckpoints) and one with the memory checkpoints
# (mem_cb.MemCheckpoints) and one with per-attention-call stats (attnstat_cb.AttnStats), eager (torch.compile undone for encoder/decoder so the per-module hooks work), after
# backend_cb.SetBackend switches every decoder attention to that backend. Then profiling\step_summary.py prints
# one side-by-side table. Eager is slower and uses more memory than compiled, so compare backends with each other.
# The custom kernel is built once in a CUDA devel image (the project image has no nvcc) and cached.
#
# Usage:  .\run_step_cmp.ps1 -DataDir "$PWD\data" [-Variant pufree|pu] [-BatchSize N] [-Backends flex,torch,custom]
# Both variants: foreach ($v in "pufree","pu") { .\run_step_cmp.ps1 -DataDir "$PWD\data" -Variant $v }
# Output: profiling\out\step_<variant>_<backend>_{time,mem}.txt / .log, and the table on screen
param(
  [Parameter(Mandatory)][string]$DataDir,
  [ValidateSet("pufree","pu")][string]$Variant = "pufree",
  [string[]]$Backends = @("flex", "torch", "custom"),
  [int]$BatchSize = 0,
  [string[]]$Passes = @("time", "mem", "attn"),   # e.g. -Passes attn to run only the attention stats pass
  [string]$Kernel = "custom_attention_host.cu",
  [string]$DevelImage = "pytorch/pytorch:2.10.0-cuda13.0-cudnn9-devel"
)

$root = $PSScriptRoot
$out = "$root\profiling\out"
$cfg = @{ pufree = "configs/toy_rechit_pufree.yaml"; pu = "configs/toy_rechit_pu.yaml" }[$Variant]
$extra = @()
if ($BatchSize -gt 0) { $extra += "--data.batch_size", "$BatchSize" }
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force $out | Out-Null

# ---- custom kernel build (cached)
$stem = [IO.Path]::GetFileNameWithoutExtension($Kernel)
$extName = "hca_$stem"
$build = "$out\custom_attn_build_$stem"
New-Item -ItemType Directory -Force $build | Out-Null
if ($Backends -contains "custom") {
  docker run --rm --gpus all -e HOME=/tmp -e PYTHONUNBUFFERED=1 `
    -v "${root}\hepattn:/hepattn" -v "${root}\profiling:/prof_cb" -v "${build}:/build" `
    $DevelImage `
    bash -c "command -v nvcc >/dev/null || { echo 'nvcc not found - use a -devel image (-DevelImage)'; exit 2; }; python3 -m venv --without-pip --system-site-packages /tmp/venv && . /tmp/venv/bin/activate && python -m pip install -q ninja && python -u /prof_cb/build_custom_attn.py $extName $Kernel /build"
  if ($LASTEXITCODE -ne 0) { throw "kernel build failed" }
}

# The pu config uses the plain MaskFormerDecoder, which passes a kv mask that flex does not support; flex needs the
# SkipMaskFormerDecoder (builds the BlockMask), which pufree already uses. For pu + flex write a copy of the pu config
# with the decoder block replaced (same layers/heads, only the decoder class differs).
$skipCfg = "configs/_pu_skip_decoder.yaml"
if ($Variant -eq "pu" -and $Backends -contains "flex") {
  $lines = Get-Content "$root\hgcal-offline-reco-rawhits\$cfg"
  $i = [array]::IndexOf($lines, "      decoder:")
  if ($i -lt 0) { throw "decoder block not found in $cfg" }
  $j = $i + 1
  while ($j -lt $lines.Count -and $lines[$j].Trim() -ne "") { $j++ }
  $block = @(
    "      decoder:",
    "        class_path: hepattn.models.skip_decoder.SkipMaskFormerDecoder",
    "        init_args:",
    "          num_decoder_layers: 4",
    "          num_queries: *num_particles",
    "          mask_attention: true",
    "          unmask_all_false: false",
    "          use_query_masks: false",
    "          decoder_layer_config:",
    "            dim: *dim",
    "            hybrid_norm: true",
    "            attn_kwargs:",
    "              num_heads: 16",
    "              attn_type: flex",
    "              torch_compile: true")
  $new = @($lines[0..($i - 1)]) + $block + @($lines[$j..($lines.Count - 1)])
  Set-Content "$root\hgcal-offline-reco-rawhits\$skipCfg" $new -Encoding utf8
}

function Invoke-Run($backend, $kind, $cb, $envs) {
  $runCfg = $cfg
  if ($Variant -eq "pu" -and $backend -eq "flex") { $runCfg = $skipCfg }
  docker run --rm --gpus all --ipc=host `
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e EARLY_STOP_STRICT=0 `
    -e STEPCMP_BACKEND=$backend -e STEPCMP_EXT=/build/$extName.so `
    @envs `
    -e PYTHONPATH=/hepattn/src:/repo/src:/prof_cb `
    -v "${root}\hepattn:/hepattn" -v "${DataDir}:/toydata" `
    -v "${root}\hgcal-offline-reco-rawhits:/repo" `
    -v "${root}\profiling:/prof_cb" -v "${out}:/prof" -v "${build}:/build" `
    -w /repo hgcal-offline-reco:local `
    python -u src/scripts/train/train_maskformer.py fit --config $runCfg `
      --data.data_dir /toydata --data.require_particles true `
      --trainer.logger.init_args.online false `
      --trainer.max_epochs 1 --trainer.limit_train_batches 6 `
      --trainer.limit_val_batches 0 --trainer.num_sanity_val_steps 0 `
      --model.lrs_config.pct_start 0.3 `
      --trainer.callbacks+=backend_cb.SetBackend --trainer.callbacks+=$cb @extra 2>&1 | Tee-Object "$out\step_${Variant}_${backend}_${kind}.log" | Select-String "SetBackend|Traceback|Error" | ForEach-Object { $_.Line }
}

foreach ($b in $Backends) {
  if ($Passes -contains "time") {
  "== $b : timing run"
  Remove-Item "$out\time_checkpoints_eager.txt" -ErrorAction SilentlyContinue
  # 6 steps: TIMECP_SKIP=1 warm-up + TIMECP_STEPS=4 averaged
  Invoke-Run $b "time" "time_cb.TimeCheckpoints" @("-e", "TIMECP_EAGER=1", "-e", "TIMECP_SKIP=1", "-e", "TIMECP_STEPS=4")
  Copy-Item "$out\time_checkpoints_eager.txt" "$out\step_${Variant}_${b}_time.txt" -ErrorAction SilentlyContinue
  }

  if ($Passes -contains "mem") {
  "== $b : memory run"
  Remove-Item "$out\mem_checkpoints_eager.txt" -ErrorAction SilentlyContinue
  Invoke-Run $b "mem" "mem_cb.MemCheckpoints" @("-e", "MEMCP_EAGER=1", "-e", "MEMCP_STEPS=3")
  Copy-Item "$out\mem_checkpoints_eager.txt" "$out\step_${Variant}_${b}_mem.txt" -ErrorAction SilentlyContinue
  }

  if ($Passes -contains "attn") {
  "== $b : attention stats run"
  Remove-Item "$out\attn_stats_eager.txt" -ErrorAction SilentlyContinue
  Invoke-Run $b "attn" "attnstat_cb.AttnStats" @("-e", "ATTNSTAT_STEPS=3")
  Copy-Item "$out\attn_stats_eager.txt" "$out\step_${Variant}_${b}_attn.txt" -ErrorAction SilentlyContinue
  }
}

"`n===== $Variant ====="
python "$root\profiling\step_summary.py" $out $Variant @Backends
