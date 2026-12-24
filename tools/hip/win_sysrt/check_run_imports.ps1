# check_run_imports.ps1 - EXPERIMENTAL: checks, without running anything, that every HIP function the run folder's
# programs import from amdhip64_7.dll is provided by the forwarder built for the installed driver (its .def).
# A missing function means Windows refuses to start that program ("entry point not found") with this driver.
# Exit 0: all present.  Exit 3: something is missing (the names are printed).  Exit 1: the check itself failed.
param(
  [Parameter(Mandatory = $true)][string]$ObjDump,
  [Parameter(Mandatory = $true)][string]$Def,
  [Parameter(Mandatory = $true)][string]$RunDir
)
$ErrorActionPreference = 'Stop'
$provided = Get-Content -LiteralPath $Def | Select-Object -Skip 2 | ForEach-Object { ($_.Trim() -split '=')[0] } |
  Where-Object { $_ }
if ($provided.Count -lt 100) { Write-Output "Could not read the forwarder's export list from $Def"; exit 1 }

$files = Get-ChildItem -LiteralPath $RunDir -File | Where-Object { '.exe', '.dll' -contains $_.Extension.ToLower() } |
  Where-Object { $_.Name -ne 'amdhip64_7.dll' }
$bad = 0
foreach ($f in $files) {
  $lines = & $ObjDump -p $f.FullName
  if ($LASTEXITCODE -ne 0) { Write-Output "llvm-objdump failed on $($f.Name)"; exit 1 }
  $dll = $null
  $imports = foreach ($line in $lines) {
    if ($line -match 'DLL Name:\s+(\S+)') { $dll = $Matches[1] }
    elseif ($dll -ieq 'amdhip64_7.dll' -and $line -match '^\s+\d+\s+(\S+)\s*$') { $Matches[1] }
  }
  $imports = @($imports | Sort-Object -Unique)
  if ($imports.Count -eq 0) { continue }
  $missing = @($imports | Where-Object { $provided -notcontains $_ })
  if ($missing.Count -eq 0) {
    Write-Output ("ok       {0}: all {1} HIP imports are provided" -f $f.Name, $imports.Count)
  } else {
    $bad++
    Write-Output ("MISSING  {0}: {1} of {2} HIP imports are not in this driver's runtime: {3}" -f $f.Name, $missing.Count,
      $imports.Count, ($missing -join ', '))
  }
}
if ($bad -gt 0) {
  Write-Output "The programs marked MISSING will not start with the installed Radeon driver's HIP runtime."
  Write-Output "Testing used a driver whose runtime is HIP 5.7. See README.md, 'What you need'."
  exit 3
}
exit 0
