# make_forward_def.ps1 - EXPERIMENTAL: writes the .def of the amdhip64_7.dll forwarder (hip57_forward.cpp): every
# export of the driver's HIP runtime forwarded by name, plus hipGetDevicePropertiesR0600 implemented here.
# Read-only on the driver's DLL; the export list is taken from the installed driver at build time.
param(
  [Parameter(Mandatory = $true)][string]$ObjDump,
  [Parameter(Mandatory = $true)][string]$Out,
  [string]$Runtime = "$env:SystemRoot\System32\amdhip64.dll"
)
$ErrorActionPreference = 'Stop'
$lines = & $ObjDump -p $Runtime
if ($LASTEXITCODE -ne 0) { throw "llvm-objdump failed on $Runtime" }
$start = [Array]::FindIndex([string[]]$lines, [Predicate[string]]{ param($x) $x -match 'Ordinal\s+RVA\s+Name' })
if ($start -lt 0) { throw "no export table in $Runtime" }
$names = $lines[($start + 1)..($lines.Count - 1)] | Where-Object { $_ -match '^\s+\d+\s+0x[0-9a-fA-F]+\s+(\S+)\s*$' } |
  ForEach-Object { $Matches[1] } | Sort-Object -Unique
if ($names.Count -lt 100) { throw "only $($names.Count) exports found in $Runtime" }
$own = @('hipGetDevicePropertiesR0600', '__hipRegisterFunction', 'hipStreamBeginCapture')
$def = @('LIBRARY amdhip64_7.dll', 'EXPORTS')
$def += $names | Where-Object { $own -notcontains $_ } | ForEach-Object { "    $_=amdhip64.$_" }
$def += $own | ForEach-Object { "    $_=strata_$_" }
[IO.File]::WriteAllLines($Out, [string[]]$def, (New-Object Text.UTF8Encoding $false))
Write-Output "forwarded $($names.Count) exports of $Runtime; implemented: $($own -join ', ')"
