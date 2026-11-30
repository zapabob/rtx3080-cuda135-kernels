<#
.SYNOPSIS
    Snapshot, apply, and restore driver-level GPU tuning for the local multi-GPU box.
.DESCRIPTION
    Uses nvidia-smi only. Baseline state is written before any change, every attempted
    change is recorded with its exit code, and -Restore replays the recorded rollback.
    Unsupported operations (common on consumer GeForce / Windows) are recorded, not
    treated as fatal, so the tuner can continue on the hardware that is present.
.EXAMPLE
    .\scripts\optimize-gpu-multigpu.ps1 -Apply -AllowActiveProcesses
    .\scripts\optimize-gpu-multigpu.ps1 -Restore
#>
[CmdletBinding()]
param(
    [string]$NvidiaSmi = 'nvidia-smi',
    [string]$StatePath = '_docs/gpu-tuning-baseline.json',
    [string]$ResultPath = '_docs/gpu-tuning-applied.json',
    [switch]$Apply,
    [switch]$Restore,
    [int]$TargetPowerWatts = 0,
    [switch]$AllowActiveProcesses,
    [switch]$SetAppClocks
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$stateFullPath = if ([IO.Path]::IsPathRooted($StatePath)) { $StatePath } else { Join-Path $repoRoot $StatePath }
$resultFullPath = if ([IO.Path]::IsPathRooted($ResultPath)) { $ResultPath } else { Join-Path $repoRoot $ResultPath }

if ($Apply -eq $Restore) {
    throw 'Specify exactly one of -Apply or -Restore.'
}

function Invoke-Smi {
    param([string[]]$Arguments, [string]$Description)

    $global:LASTEXITCODE = $null
    $lines = & $NvidiaSmi @Arguments 2>&1 | ForEach-Object { [string]$_ }
    $exitCode = $global:LASTEXITCODE
    return [pscustomobject]@{
        Description = $Description
        Arguments   = $Arguments
        ExitCode    = $exitCode
        Text        = ($lines -join [Environment]::NewLine)
    }
}

function Get-GpuState {
    $query = 'index,uuid,name,power.limit,power.max_limit,power.min_limit,clocks.max.graphics,clocks.max.memory'
    $result = Invoke-Smi -Arguments @("--query-gpu=$query", '--format=csv,noheader,nounits') -Description 'GPU state query'
    if ($result.ExitCode -ne 0) {
        throw "GPU state query failed: $($result.Text)"
    }

    $gpus = @()
    foreach ($line in ($result.Text -split "`r?`n")) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $parts = @($line -split ',' | ForEach-Object { $_.Trim() })
        $gpus += [pscustomobject]@{
            Index            = [int]$parts[0]
            Uuid             = $parts[1]
            Name             = $parts[2]
            PowerLimitWatts  = [double]$parts[3]
            PowerMaxWatts    = [double]$parts[4]
            PowerMinWatts    = [double]$parts[5]
            MaxGraphicsClock = [int]$parts[6]
            MaxMemoryClock   = [int]$parts[7]
        }
    }
    if ($gpus.Count -eq 0) { throw 'No GPUs were returned by nvidia-smi.' }
    return $gpus
}

function Get-ActiveProcesses {
    $result = Invoke-Smi -Arguments @(
        '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader,nounits'
    ) -Description 'Active GPU process query'
    $processes = @()
    foreach ($line in ($result.Text -split "`r?`n")) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $parts = @($line -split ',' | ForEach-Object { $_.Trim() })
        $processes += [pscustomobject]@{ Uuid = $parts[0]; Pid = $parts[1]; Name = $parts[2] }
    }
    return $processes
}

function New-ActionRecord {
    param([object]$Gpu, [string]$Kind, [string]$Status, [string]$Reason, [object]$SmiResult, [string[]]$RestoreArguments)

    return [ordered]@{
        Kind        = $Kind
        Status      = $Status
        GpuIndex    = $Gpu.Index
        GpuUuid     = $Gpu.Uuid
        GpuName     = $Gpu.Name
        Reason      = $Reason
        ExitCode    = if ($null -eq $SmiResult) { $null } else { $SmiResult.ExitCode }
        Output      = if ($null -eq $SmiResult) { '' } else { $SmiResult.Text }
        RestoreArgs = $RestoreArguments
    }
}

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator
)

if ($Restore) {
    if (-not (Test-Path -LiteralPath $stateFullPath -PathType Leaf)) {
        throw "Baseline state not found: $stateFullPath"
    }
    $baseline = Get-Content -LiteralPath $stateFullPath -Raw | ConvertFrom-Json
    $restoreLog = @()
    foreach ($action in $baseline.Actions) {
        if (($action.Status -ne 'applied' -and $action.Status -ne 'requested_unverified') -or
            -not $action.RestoreArgs -or $action.RestoreArgs.Count -eq 0) {
            continue
        }
        $result = Invoke-Smi -Arguments ([string[]]$action.RestoreArgs) -Description "Restore $($action.Kind) on GPU $($action.GpuIndex)"
        $restoreLog += [ordered]@{
            Kind = $action.Kind; GpuIndex = $action.GpuIndex; ExitCode = $result.ExitCode; Output = $result.Text
        }
        Write-Output "[RESTORE] GPU $($action.GpuIndex) $($action.Kind): rc=$($result.ExitCode)"
    }
    $restorePath = Join-Path (Split-Path -Parent $resultFullPath) 'gpu-tuning-restored.json'
    $restoreLog | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $restorePath -Encoding UTF8
    Write-Output "[INFO] Restore log: $restorePath"
    return
}

$gpus = Get-GpuState
$processes = Get-ActiveProcesses
$actions = @()
$now = (Get-Date).ToString('o')

# Persist baseline BEFORE any state change so -Restore is always available.
$baseline = [ordered]@{
    Version    = 1
    CapturedAt = $now
    IsAdmin    = $isAdmin
    Gpus       = @($gpus | ForEach-Object { [ordered]@{
        Index = $_.Index; Uuid = $_.Uuid; Name = $_.Name
        PowerLimitWatts = $_.PowerLimitWatts; PowerMaxWatts = $_.PowerMaxWatts
        PowerMinWatts = $_.PowerMinWatts
    } })
    Actions    = @()
}
$baseline | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $stateFullPath -Encoding UTF8
Write-Output "[INFO] Baseline written to $stateFullPath"

foreach ($gpu in $gpus) {
    $gpuProcesses = @($processes | Where-Object { $_.Uuid -eq $gpu.Uuid })
    $hasActiveWork = $gpuProcesses.Count -gt 0
    Write-Output "[INFO] GPU $($gpu.Index) $($gpu.Name): power=$($gpu.PowerLimitWatts)W (max=$($gpu.PowerMaxWatts)W), active_processes=$($gpuProcesses.Count)"

    # 1. Persistence mode reduces per-process CUDA init latency on Linux drivers.
    #    Consumer Windows drivers commonly report N/A; record that honestly.
    $persistence = Invoke-Smi -Arguments @('-pm', '1', '-i', [string]$gpu.Index) -Description "Persistence mode GPU $($gpu.Index)"
    # This consumer driver reports Persistence Mode as N/A even after rc=0. Do not
    # claim a verified state change that nvidia-smi cannot confirm.
    $persistenceStatus = if ($persistence.ExitCode -ne 0) { 'unsupported' } else { 'requested_unverified' }
    $actions += New-ActionRecord -Gpu $gpu -Kind 'persistence_mode' -Status $persistenceStatus `
        -Reason 'Requested to reduce CUDA context startup overhead; driver reports N/A, so the effect is not verifiable.' `
        -SmiResult $persistence -RestoreArguments @('-pm', '0', '-i', [string]$gpu.Index)
    Write-Output "[APPLY] GPU $($gpu.Index) persistence: $persistenceStatus (rc=$($persistence.ExitCode))"

    # 2. Power limit: driver-level headroom for sustained Tensor Core clocks.
    $targetWatts = if ($TargetPowerWatts -gt 0) { $TargetPowerWatts } else { $gpu.PowerMaxWatts }
    if ($targetWatts -le $gpu.PowerLimitWatts) {
        $actions += New-ActionRecord -Gpu $gpu -Kind 'power_limit' -Status 'unchanged' `
            -Reason "Target $targetWatts W is not above current $($gpu.PowerLimitWatts) W." `
            -SmiResult $null -RestoreArguments @()
    }
    elseif ($targetWatts -gt $gpu.PowerMaxWatts) {
        $actions += New-ActionRecord -Gpu $gpu -Kind 'power_limit' -Status 'rejected' `
            -Reason "Target $targetWatts W exceeds driver maximum $($gpu.PowerMaxWatts) W." `
            -SmiResult $null -RestoreArguments @()
    }
    elseif ($hasActiveWork -and -not $AllowActiveProcesses) {
        $actions += New-ActionRecord -Gpu $gpu -Kind 'power_limit' -Status 'skipped' `
            -Reason "Active GPU processes detected; pass -AllowActiveProcesses to override." `
            -SmiResult $null -RestoreArguments @()
    }
    else {
        $power = Invoke-Smi -Arguments @('-pl', ([string]$targetWatts), '-i', [string]$gpu.Index) -Description "Power limit GPU $($gpu.Index)"
        $powerStatus = if ($power.ExitCode -eq 0) { 'applied' } else { 'unsupported' }
        $actions += New-ActionRecord -Gpu $gpu -Kind 'power_limit' -Status $powerStatus `
            -Reason ("Target {0} W; active_processes={1}; allow_active={2}." -f $targetWatts, $hasActiveWork, [bool]$AllowActiveProcesses) `
            -SmiResult $power -RestoreArguments @('-pl', ([string]$gpu.PowerLimitWatts), '-i', [string]$gpu.Index)
        Write-Output "[APPLY] GPU $($gpu.Index) power limit -> $targetWatts W: $powerStatus (rc=$($power.ExitCode))"
    }

    # 3. Application clocks are deprecated on consumer GeForce drivers. Opt-in only.
    if ($SetAppClocks) {
        $clocks = Invoke-Smi -Arguments @('-ac', ([string]$gpu.MaxGraphicsClock), ([string]$gpu.MaxMemoryClock), '-i', [string]$gpu.Index) `
            -Description "Application clocks GPU $($gpu.Index)"
        $clockStatus = if ($clocks.ExitCode -eq 0) { 'applied' } else { 'unsupported' }
        $actions += New-ActionRecord -Gpu $gpu -Kind 'application_clocks' -Status $clockStatus `
            -Reason 'Explicit -SetAppClocks requested; locked to driver-reported maxima.' `
            -SmiResult $clocks -RestoreArguments @('-rac', '-i', [string]$gpu.Index)
        Write-Output "[APPLY] GPU $($gpu.Index) app clocks: $clockStatus (rc=$($clocks.ExitCode))"
    }
    else {
        $actions += New-ActionRecord -Gpu $gpu -Kind 'application_clocks' -Status 'not_requested' `
            -Reason 'Requires explicit -SetAppClocks; deprecated on consumer GeForce drivers.' `
            -SmiResult $null -RestoreArguments @()
    }
}

$baseline.Actions = @($actions)
$baseline | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $stateFullPath -Encoding UTF8
$postState = Get-GpuState
$result = [ordered]@{
    AppliedAt = (Get-Date).ToString('o')
    IsAdmin   = $isAdmin
    Actions   = @($actions)
    PostState = @($postState | ForEach-Object { [ordered]@{
        Index = $_.Index; Name = $_.Name; PowerLimitWatts = $_.PowerLimitWatts
    } })
}
$result | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $resultFullPath -Encoding UTF8
Write-Output "[INFO] Apply result: $resultFullPath"
