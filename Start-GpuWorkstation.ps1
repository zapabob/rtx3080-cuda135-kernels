<#
.SYNOPSIS
    Build and test CUDA kernels, or run local models with Strata and llama-server.
.DESCRIPTION
    Requires Windows PowerShell 5.1 or PowerShell 7. GPU workloads receive UUID-based
    CUDA visibility in their child environment. No persistent host settings change.
    The VRChat profile reserves a GPU for rendering; it does not select VRChat's adapter.
.EXAMPLE
    .\Start-GpuWorkstation.ps1 -Action Configure
    .\Start-GpuWorkstation.ps1 -Action Doctor
    .\Start-GpuWorkstation.ps1 -Action Build -DryRun
    .\Start-GpuWorkstation.ps1 -Action Verify -Gpu 'GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx'
    .\Start-GpuWorkstation.ps1 -Action Llm -Profile VRChat -DryRun
    .\Start-GpuWorkstation.ps1 -Action Strata -Profile VRChat
#>
[CmdletBinding()]
param(
    [ValidateSet('Menu', 'Configure', 'Doctor', 'Build', 'Verify', 'Benchmark', 'Llm', 'Strata', 'StopStrata')]
    [string]$Action = 'Menu',
    [ValidateSet('Single', 'Dual', 'VRChat')][string]$Profile = 'Single',
    [string]$ConfigPath,
    [string[]]$Gpu,
    [string]$ModelPath,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$explicitConfigPath = $PSBoundParameters.ContainsKey('ConfigPath')
if (-not $explicitConfigPath) {
    $ConfigPath = Join-Path $PSScriptRoot 'gpu-workstation.local.json'
}

function Get-LauncherConfig {
    if (Test-Path -LiteralPath $ConfigPath -PathType Leaf) {
        return Read-GpuWorkstationConfig -Path $ConfigPath -RepositoryRoot $PSScriptRoot
    }
    if ($explicitConfigPath) { throw "Configuration not found: $ConfigPath" }
    $config = Read-GpuWorkstationConfig -Path (Join-Path $PSScriptRoot 'config/gpu-workstation.example.json') -RepositoryRoot $PSScriptRoot
    $config._ConfigDirectory = $PSScriptRoot
    $config._ConfigPath = $ConfigPath
    Write-Host 'No local configuration yet; using defaults. Use -Action Configure to set GPU UUIDs and local LLM paths.'
    return $config
}

function Invoke-LauncherAction {
    param([string]$RequestedAction)
    if ($RequestedAction -in 'Strata','StopStrata') {
        if ($Gpu -or $ModelPath) { throw 'Strata uses the model and cards in its saved workstation profile.' }
        $mode = if ($Profile -eq 'Dual') { 'Dual' } else { 'Game' }
        & (Join-Path $PSScriptRoot 'Start-Strata.ps1') -Mode $mode -Stop:($RequestedAction -eq 'StopStrata') -Plan:$DryRun | Out-Host
        return $LASTEXITCODE
    }
    if ($RequestedAction -eq 'Configure') {
        if ($DryRun) { Write-Host "[DRY RUN] Configure would prompt for settings and save: $ConfigPath"; return 0 }
        [void](Initialize-GpuWorkstationConfig -Path $ConfigPath -RepositoryRoot $PSScriptRoot)
        return 0
    }
    $config = Get-LauncherConfig
    if ($RequestedAction -eq 'Doctor') {
        $checks = @(Test-GpuWorkstation -Config $config -RepositoryRoot $PSScriptRoot)
        Write-Host (($checks | Format-Table Status, Name, Detail -Wrap -AutoSize | Out-String).TrimEnd())
        Write-Host 'Doctor checks discovery and local files; CUDA execution and model fit require Verify/Llm on this PC.'
        if (@($checks | Where-Object { $_.Status -eq 'FAIL' }).Count -gt 0) { return 1 }
        return 0
    }
    $parameters = @{
        Action = $RequestedAction; Profile = $Profile; Config = $config; RepositoryRoot = $PSScriptRoot
    }
    if ($null -ne $Gpu -and $Gpu.Count -gt 0) { $parameters.Gpu = $Gpu }
    if (-not [string]::IsNullOrWhiteSpace($ModelPath)) { $parameters.ModelPath = $ModelPath }
    $plans = @(New-GpuWorkstationPlan @parameters)
    foreach ($plan in $plans) {
        $code = Invoke-GpuWorkstationPlan -Plan $plan -DryRun:$DryRun
        if ($code -ne 0) { return $code }
    }
    return 0
}

try {
    if (-not [IO.Path]::IsPathRooted($ConfigPath)) { $ConfigPath = Join-Path $PSScriptRoot $ConfigPath }
    $ConfigPath = [IO.Path]::GetFullPath($ConfigPath)
    $modulePath = Join-Path $PSScriptRoot 'scripts/GpuWorkstation.psm1'
    if (-not (Test-Path -LiteralPath $modulePath -PathType Leaf)) {
        throw "Missing file: $modulePath. Extract the entire ZIP before starting; keep the scripts and config folders beside this script."
    }
    Import-Module $modulePath -Force
    if ($Action -ne 'Menu') { exit (Invoke-LauncherAction $Action) }
    $lastCode = 0
    while ($true) {
        Write-Host ''
        Write-Host "GPU workstation | Profile: $Profile"
        Write-Host '1 Configure  2 Doctor  3 Build  4 Verify  5 Benchmark  6 llama-server  7 Start Strata  8 Stop Strata  P Profile  Q Quit'
        $choice = Read-Host 'Choose an action'
        if ([Console]::IsInputRedirected -and $null -eq $choice) {
            throw 'No interactive input is available. Open Start-GpuWorkstation.cmd, or run in a terminal and specify -Action for noninteractive use.'
        }
        if ([string]::IsNullOrWhiteSpace($choice)) { continue }
        $choice = $choice.Trim()
        if ($choice -ieq 'Q') { exit $lastCode }
        if ($choice -ieq 'P') {
            $selection = Read-Host 'Profile: Single, Dual, or VRChat'
            if ($null -ne $selection) { $selection = $selection.Trim() }
            if ($selection -iin @('Single', 'Dual', 'VRChat')) { $Profile = $selection }
            else { Write-Host 'Choose Single, Dual, or VRChat.' }
            continue
        }
        $actions = @{ '1' = 'Configure'; '2' = 'Doctor'; '3' = 'Build'; '4' = 'Verify'; '5' = 'Benchmark'; '6' = 'Llm'; '7' = 'Strata'; '8' = 'StopStrata' }
        if (-not $actions.ContainsKey($choice)) { Write-Host 'Choose a listed action.'; continue }
        try { $lastCode = Invoke-LauncherAction $actions[$choice] }
        catch { $lastCode = 1; Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red }
    }
}
catch {
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "PowerShell: $($PSVersionTable.PSVersion); launcher: $PSCommandPath"
    if (-not [string]::IsNullOrWhiteSpace($_.InvocationInfo.PositionMessage)) {
        Write-Host $_.InvocationInfo.PositionMessage
    }
    Write-Host 'Copy the ERROR text above when asking for help. Start-GpuWorkstation.cmd keeps this window open after exit.'
    exit 1
}
