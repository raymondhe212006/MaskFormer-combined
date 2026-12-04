# Runs profiling\test_flex_skip.py in the project container: NaN check on fully masked rows, flex block-skip vs torch SDPA
# (forward + gradients, both q<-hits and hits<-q directions), several tile sizes and head dims, non-multiple sizes.
# Usage:  .\run_test_flex_skip.ps1 [-Hepattn fast] [-B 4] [-N 512] [-M 8192] [-Tiles 128x128,16x64] [-HeadDims 8,16] [-NoCompile]
# Output: console + profiling\out\test_flex_skip.log
param(
  [ValidateSet("fast","org")][string]$Hepattn = "fast",   # the skip decoder only exists in the fast fork
  [int]$B = 4,
  [int]$N = 512,
  [int]$M = 8192,
  [int]$Heads = 16,
  [string[]]$Tiles = @("128x128", "16x64"),
  [int[]]$HeadDims = @(8, 16),
  [double]$EmptyFrac = 0.5,
  [switch]$NoCompile
)

$root = $PSScriptRoot
$hepDir = if ($Hepattn -eq "fast") { "hepattn" } else { "hepattn_org" }
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"
New-Item -ItemType Directory -Force "$root\profiling\out" | Out-Null
$log = "$root\profiling\out\test_flex_skip.log"

$pyArgs = @("--B", "$B", "--N", "$N", "--M", "$M", "--heads", "$Heads", "--empty-frac", "$EmptyFrac", "--tiles") + $Tiles + @("--head-dims") + ($HeadDims | ForEach-Object { "$_" })
if ($NoCompile) { $pyArgs += "--no-compile" }

docker run --rm --gpus all --ipc=host `
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 `
  -e PYTHONPATH=/${hepDir}/src:/prof_cb `
  -v "${root}\${hepDir}:/${hepDir}" -v "${root}\profiling:/prof_cb" `
  -w /prof_cb hgcal-offline-reco:local `
  python -u test_flex_skip.py @pyArgs 2>&1 | Tee-Object $log
