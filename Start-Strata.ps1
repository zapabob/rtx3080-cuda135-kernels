<#
.SYNOPSIS
    Start or stop the local Inkling model using a registered Strata profile.
.EXAMPLE
    .\Start-Strata.ps1 Game
    .\Start-Strata.ps1 Game -Stop
    .\Start-Strata.ps1 Dual
#>
[CmdletBinding()]
param(
    [ValidateSet('Game','Dual')][string]$Mode = 'Game',
    [switch]$Stop,
    [switch]$Plan
)
$ErrorActionPreference = 'Stop'
$command = Join-Path $env:LOCALAPPDATA 'Programs/Strata/control/bin/strata.cmd'
$profileName = if ($Mode -eq 'Dual') { 'workstation-dual' } else { 'workstation-vrchat' }
if (-not ($Stop -or $Plan) -and $Mode -eq 'Dual' -and (Get-Process -Name VRChat -ErrorAction SilentlyContinue)) {
    throw 'VRChat is open. Choose Game for RTX 3080 inference, or start Dual after leaving VRChat.'
}
$operation = if ($Stop) { 'stop' } else { 'start' }
$arguments = @('runtime', $operation, '--profile', $profileName, '--wait', '450')
if ($Plan) { $arguments += '--plan' }
$prior = $env:STRATA_RAM_SQUEEZE
try {
    $env:STRATA_RAM_SQUEEZE = 'auto'
    & $command @arguments
    $code = $LASTEXITCODE
} finally {
    $env:STRATA_RAM_SQUEEZE = $prior
}
exit $code
