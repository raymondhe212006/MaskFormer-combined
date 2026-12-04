# Short real training runs of the flex block-skip decoder, the torch (dense mask, SDPA efficient) decoder and the custom CUDA kernel decoder with the same seed, data order and
# initial weights, logging the loss and the wall time of every step, then a side-by-side table.
# Usage:
#   .\run_loss_cmp.ps1 -DataDir "$PWD\data"                       # 100 steps, flex then torch, from scratch
#   .\run_loss_cmp.ps1 -DataDir "$PWD\data" -Steps 200 -Ckpt after_epoch4.ckpt
#   .\run_loss_cmp.ps1 -DataDir "$PWD\data" -Backends flex        # only one backend (table needs both)
#   -Ckpt      start both runs from this checkpoint in profiling\out\ckpt (default: random init, same seed)
#   -Window    steps per row of the table (default 20)
# Output: profiling\out\loss_flex.jsonl, loss_torch.jsonl (one line per step), losscmp_<backend>.log
param(
  [Parameter(Mandatory)][string]$DataDir,
  [int]$Steps = 100,
  [string[]]$Backends = @("flex", "torch", "custom"),
  [string]$Kernel = "custom_attention_host.cu",
  [string]$DevelImage = "pytorch/pytorch:2.10.0-cuda13.0-cudnn9-devel",
  [int]$BatchSize = 0,
  [string]$Ckpt = "",
  [string]$Config = "configs/toy_rechit_pufree.yaml",
  [int]$Window = 20
)

$root = $PSScriptRoot
$hepDir = "hepattn"   # the skip decoder only exists in the fast fork
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force "$root\profiling\out" | Out-Null
$extra = @()
if ($BatchSize -gt 0) { $extra += "--data.batch_size", "$BatchSize" }
$ckptEnv = if ($Ckpt) { @("-e", "LOSSLOG_CKPT=/prof/ckpt/$Ckpt") } else { @() }

# the custom kernel needs nvcc: build it once in a devel image (cached, only rebuilt when the sources change)
$stem = [IO.Path]::GetFileNameWithoutExtension($Kernel)
$extName = "hca_$stem"
$build = "$root\profiling\out\custom_attn_build_$stem"
if ($Backends -contains "custom") {
  New-Item -ItemType Directory -Force $build | Out-Null
  docker run --rm --gpus all -e HOME=/tmp -e PYTHONUNBUFFERED=1 `
    -v "${root}\hepattn:/hepattn" -v "${root}\profiling:/prof_cb" -v "${build}:/build" `
    $DevelImage `
    bash -c "command -v nvcc >/dev/null || { echo 'nvcc not found - use a -devel image (-DevelImage)'; exit 2; }; python3 -m venv --without-pip --system-site-packages /tmp/venv && . /tmp/venv/bin/activate && python -m pip install -q ninja && python -u /prof_cb/build_custom_attn.py $extName $Kernel /build"
  if ($LASTEXITCODE -ne 0) { throw "kernel build failed" }
}

foreach ($b in $Backends) {
  "== backend: $b ($Steps steps)"
  docker run --rm --gpus all --ipc=host `
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e EARLY_STOP_STRICT=0 `
    -e LOSSLOG_TAG=$b -e LOSSLOG_BACKEND=$b -e LOSSLOG_EXT=/build/$extName.so `
    @ckptEnv `
    -e PYTHONPATH=/${hepDir}/src:/repo/src:/prof_cb `
    -v "${root}\${hepDir}:/${hepDir}" -v "${DataDir}:/toydata" `
    -v "${root}\hgcal-offline-reco-rawhits:/repo" `
    -v "${root}\profiling:/prof_cb" -v "${root}\profiling\out:/prof" -v "${build}:/build" `
    -w /repo hgcal-offline-reco:local `
    python -u src/scripts/train/train_maskformer.py fit --config $Config `
      --data.data_dir /toydata --data.require_particles true `
      --trainer.logger.init_args.online false `
      --trainer.max_epochs 1 --trainer.limit_train_batches $Steps `
      --trainer.limit_val_batches 0 --trainer.num_sanity_val_steps 0 `
      --model.lrs_config.pct_start 0.3 `
      --trainer.callbacks+=loss_cb.LossLog @extra 2>&1 | Tee-Object "$root\profiling\out\losscmp_$b.log" | Select-String "LossLog|Traceback|Error" | ForEach-Object { $_.Line }
}

# ---- side-by-side table ----
$data = @{}
foreach ($b in $Backends) {
  $p = "$root\profiling\out\loss_$b.jsonl"
  if (Test-Path $p) { $data[$b] = @(Get-Content $p | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json }) }
}
if ($data.Count -eq 0) { "no loss files found"; exit 1 }
$n = ($data.Values | ForEach-Object { $_.Count } | Measure-Object -Minimum).Minimum
""
"== mean train loss per window of $Window steps (same seed / data order / initial weights)"
$header = "{0,-12}" -f "steps"
foreach ($b in $Backends) { if ($data.ContainsKey($b)) { $header += "{0,14}" -f $b } }
if ($data.ContainsKey("flex") -and $data.ContainsKey("torch")) { $header += "{0,14}" -f "flex/torch-1" }
if ($data.ContainsKey("custom") -and $data.ContainsKey("torch")) { $header += "{0,14}" -f "custom/torch-1" }
$header
for ($s = 0; $s -lt $n; $s += $Window) {
  $e = [Math]::Min($s + $Window, $n) - 1
  $row = "{0,-12}" -f "$s-$e"
  $means = @{}
  foreach ($b in $Backends) {
    if (-not $data.ContainsKey($b)) { continue }
    $m = ($data[$b][$s..$e] | ForEach-Object { $_.loss } | Measure-Object -Average).Average
    $means[$b] = $m
    $row += "{0,14:N4}" -f $m
  }
  if ($means.ContainsKey("flex") -and $means.ContainsKey("torch")) { $row += "{0,13:P2}" -f (($means["flex"] / $means["torch"]) - 1) }
  if ($means.ContainsKey("custom") -and $means.ContainsKey("torch")) { $row += "{0,13:P2}" -f (($means["custom"] / $means["torch"]) - 1) }
  $row
}
""
"== speed and memory (first 5 steps excluded: compile / allocator warm-up)"
foreach ($b in $Backends) {
  if (-not $data.ContainsKey($b)) { continue }
  $sel = $data[$b] | Where-Object { $_.step -ge 5 }
  $ms = ($sel | ForEach-Object { $_.ms } | Measure-Object -Average).Average
  $peak = ($data[$b] | ForEach-Object { $_.peak_gib } | Measure-Object -Maximum).Maximum
  "{0,-8} mean step {1,8:N1} ms   peak GPU memory {2,6:N2} GiB   first step {3,8:N0} ms (includes compile)" -f $b, $ms, $peak, $data[$b][0].ms
}
if ($data.ContainsKey("custom")) {
  $c = ($data["custom"] | Where-Object { $_.step -ge 5 } | ForEach-Object { $_.ms } | Measure-Object -Average).Average
  foreach ($o in @("flex", "torch")) {
    if ($data.ContainsKey($o)) {
      $x = ($data[$o] | Where-Object { $_.step -ge 5 } | ForEach-Object { $_.ms } | Measure-Object -Average).Average
      "speedup custom vs {0}: {1:N2}x" -f $o, ($x / $c)
    }
  }
}
if ($data.ContainsKey("flex") -and $data.ContainsKey("torch")) {
  $f = ($data["flex"] | Where-Object { $_.step -ge 5 } | ForEach-Object { $_.ms } | Measure-Object -Average).Average
  $t = ($data["torch"] | Where-Object { $_.step -ge 5 } | ForEach-Object { $_.ms } | Measure-Object -Average).Average
  "speedup flex vs torch: {0:N2}x" -f ($t / $f)
}
