# Runs the stage timer and the memory checkpoints back to back (separate runs: both hook the same modules).
# Usage:  .\run_both.ps1 -Variant base|sector|pu -Hepattn fast|org -DataDir <path> [-BatchSize N] [-MaxNodes N] [-Compiled] [-Profile]
#   -Profile also runs the op-level torch.profiler after the two.
param(
  [Parameter(Mandatory)][ValidateSet("base","sector","pu")][string]$Variant,
  [Parameter(Mandatory)][ValidateSet("fast","org")][string]$Hepattn,
  [Parameter(Mandatory)][string]$DataDir,
  [int]$BatchSize = 0,
  [int]$MaxNodes = 0,
  [switch]$Compiled,
  [switch]$Profile
)
$a = @{ Variant = $Variant; Hepattn = $Hepattn; DataDir = $DataDir; BatchSize = $BatchSize; MaxNodes = $MaxNodes; Compiled = $Compiled }
& "$PSScriptRoot\run_timing.ps1" @a
& "$PSScriptRoot\run_memcheck.ps1" @a
if ($Profile) { & "$PSScriptRoot\run_timing.ps1" @a -Profile }
