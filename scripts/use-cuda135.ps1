<#
.SYNOPSIS
    Selects an installed CUDA Toolkit 13.5 for the current process.
.DESCRIPTION
    Checks nvcc itself; the CUDA version displayed by nvidia-smi is not used to
    detect an installed Toolkit. Persistent User environment changes are opt-in.
.EXAMPLE
    .\scripts\use-cuda135.ps1
    .\scripts\use-cuda135.ps1 -CudaRoot 'D:\CUDA\v13.5'
    .\scripts\use-cuda135.ps1 -PersistUserEnv
#>
[CmdletBinding()]
param(
    [string]$CudaRoot = '',
    [switch]$PersistUserEnv
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$runningOnWindows = [Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT

if ($PersistUserEnv -and -not $runningOnWindows) {
    throw '-PersistUserEnv is supported only on Windows. Omit it to select CUDA for this process.'
}

function Get-Cuda135RootFromCompiler {
    param([string]$CompilerPath)

    if (-not (Test-Path -LiteralPath $CompilerPath -PathType Leaf)) { return $null }
    $CompilerPath = (Resolve-Path -LiteralPath $CompilerPath).ProviderPath
    $compilerDirectory = Split-Path -Parent $CompilerPath
    if ((Split-Path -Leaf $compilerDirectory) -eq 'x64') {
        $compilerDirectory = Split-Path -Parent $compilerDirectory
    }
    return (Split-Path -Parent $compilerDirectory)
}

function Get-Cuda135Path {
    param([string[]]$Prefix, [string]$ExistingPath)

    $parts = @()
    $separator = [IO.Path]::PathSeparator
    foreach ($part in @($Prefix) + @($ExistingPath -split [regex]::Escape([string]$separator))) {
        if (-not [string]::IsNullOrWhiteSpace($part) -and $parts -notcontains $part) {
            $parts += $part
        }
    }
    return ($parts -join $separator)
}

$explicitRoot = -not [string]::IsNullOrWhiteSpace($CudaRoot)
$candidateRoots = @()
if ($explicitRoot) {
    $candidateRoots = @($CudaRoot)
}
else {
    $candidateRoots += @($env:CUDA_PATH_V13_5, $env:CUDA_PATH, $env:CUDA_HOME)
    if (-not [string]::IsNullOrWhiteSpace($env:CUDACXX)) {
        $candidateRoots += Get-Cuda135RootFromCompiler -CompilerPath $env:CUDACXX.Trim('"')
    }
    if ($runningOnWindows) {
        foreach ($programFilesPath in @($env:ProgramW6432, $env:ProgramFiles)) {
            if (-not [string]::IsNullOrWhiteSpace($programFilesPath)) {
                $candidateRoots += Join-Path $programFilesPath 'NVIDIA GPU Computing Toolkit\CUDA\v13.5'
            }
        }
    }
    else {
        $candidateRoots += @('/usr/local/cuda-13.5', '/opt/cuda-13.5', '/usr/local/cuda', '/opt/cuda')
    }

    $nvccCommandName = if ($runningOnWindows) { 'nvcc.exe' } else { 'nvcc' }
    $nvccCommands = @(Get-Command $nvccCommandName -CommandType Application -All -ErrorAction SilentlyContinue)
    foreach ($command in $nvccCommands) {
        $candidateRoots += Get-Cuda135RootFromCompiler -CompilerPath $command.Source
    }
}

$seenRoots = @()
$failures = @()
$selectedRoot = $null
$selectedCompiler = $null
$selectedVersionOutput = $null
$compilerName = if ($runningOnWindows) { 'nvcc.exe' } else { 'nvcc' }
foreach ($candidate in $candidateRoots) {
    if ([string]::IsNullOrWhiteSpace($candidate)) { continue }
    $candidate = [Environment]::ExpandEnvironmentVariables($candidate.Trim().Trim('"'))
    if ($seenRoots -contains $candidate) { continue }
    $seenRoots += $candidate

    if (-not (Test-Path -LiteralPath $candidate -PathType Container)) {
        $failures += "$candidate (directory not found)"
        continue
    }
    $root = (Resolve-Path -LiteralPath $candidate).ProviderPath
    $compilerPaths = @(
        (Join-Path (Join-Path $root 'bin') $compilerName),
        (Join-Path (Join-Path (Join-Path $root 'bin') 'x64') $compilerName)
    )
    $foundCompiler = $false
    foreach ($compiler in $compilerPaths) {
        if (-not (Test-Path -LiteralPath $compiler -PathType Leaf)) { continue }
        $foundCompiler = $true

        # PowerShell 5.1 can turn native stderr into ErrorRecords even on success.
        # Capture it as text, then check the actual exit code on both PS versions.
        $oldErrorActionPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            $PSNativeCommandUseErrorActionPreference = $false
            $global:LASTEXITCODE = $null
            $versionLines = @(& $compiler --version 2>&1 | ForEach-Object { [string]$_ })
            $versionExitCode = $global:LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $oldErrorActionPreference
        }
        $versionOutput = $versionLines -join [Environment]::NewLine
        if ($null -eq $versionExitCode -or $versionExitCode -ne 0) {
            $failures += "$compiler (nvcc --version failed; exit code: $versionExitCode)"
            continue
        }
        if ($versionOutput -notmatch '\brelease\s+13\.5(?:[,\s]|$)') {
            $failures += "$compiler (nvcc does not report CUDA Toolkit release 13.5)"
            continue
        }

        $selectedRoot = $root
        $selectedCompiler = $compiler
        $selectedVersionOutput = $versionOutput
        break
    }
    if ($selectedCompiler) { break }
    if (-not $foundCompiler) {
        $failures += "$root (no $compilerName in bin or bin/x64)"
    }
}

if (-not $selectedCompiler) {
    $details = if ($failures.Count -gt 0) { [Environment]::NewLine + ($failures -join [Environment]::NewLine) } else { '' }
    throw ("CUDA Toolkit 13.5 was not found. Install the Toolkit, then pass -CudaRoot <toolkit-directory> " +
        "or set CUDA_PATH_V13_5. A driver or nvidia-smi CUDA version is not an installed Toolkit." + $details)
}

$prefix = @()
foreach ($directory in @(
    (Split-Path -Parent $selectedCompiler),
    (Join-Path $selectedRoot 'bin'),
    (Join-Path (Join-Path $selectedRoot 'bin') 'x64'),
    (Join-Path $selectedRoot 'libnvvp')
)) {
    if ((Test-Path -LiteralPath $directory -PathType Container) -and $prefix -notcontains $directory) {
        $prefix += $directory
    }
}

$env:CUDA_PATH = $selectedRoot
$env:CUDA_PATH_V13_5 = $selectedRoot
$env:CUDACXX = $selectedCompiler
$env:PATH = Get-Cuda135Path -Prefix $prefix -ExistingPath ([string]$env:PATH)

if ($PersistUserEnv) {
    [Environment]::SetEnvironmentVariable('CUDA_PATH', $selectedRoot, 'User')
    [Environment]::SetEnvironmentVariable('CUDA_PATH_V13_5', $selectedRoot, 'User')
    [Environment]::SetEnvironmentVariable('CUDACXX', $selectedCompiler, 'User')
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $updatedUserPath = Get-Cuda135Path -Prefix $prefix -ExistingPath ([string]$userPath)
    [Environment]::SetEnvironmentVariable('Path', $updatedUserPath, 'User')
    Write-Output '[INFO] Persisted CUDA 13.5 to User environment variables. Restart terminals to apply globally.'
}

Write-Output "[INFO] Active CUDA_PATH = $env:CUDA_PATH"
Write-Output $selectedVersionOutput
