# Runs BOTH real-data attention benchmarks (replayed under bf16 autocast, as in training), pufree and pu:
#   1. forward only      (run_fwd_bench.ps1)  ->  profiling\out\fwd_bench_<variant>.log
#   2. forward + backward (run_bwd_bench.ps1) ->  profiling\out\bwd_bench_<variant>.log
# Usage:  .\run_fwd_bwd_bench.ps1 [-DataDir <dir>] [-Variant pufree,pu] [-Fp32]
#   -Fp32   replay in plain fp32 instead of bf16 autocast (the old behaviour)
param(
  [string]$DataDir = "",
  [ValidateSet("pufree","pu")][string[]]$Variant = @("pufree","pu"),
  [switch]$Fp32
)

$root = $PSScriptRoot
if (-not $DataDir) { $DataDir = "$root\data" }
$env:ATTNCMP_AUTOCAST = if ($Fp32) { "0" } else { "1" }

"=== forward ==="
& "$root\run_fwd_bench.ps1" -DataDir $DataDir -Variant $Variant
"=== forward + backward ==="
& "$root\run_bwd_bench.ps1" -DataDir $DataDir -Variant $Variant
