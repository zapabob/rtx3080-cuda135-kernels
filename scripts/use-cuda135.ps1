<#
.SYNOPSIS
    Switches the active PowerShell session (or optionally User environment) to CUDA Toolkit 13.5.
.EXAMPLE
    .\scripts\use-cuda135.ps1
    .\scripts\use-cuda135.ps1 -PersistUserEnv
#>
[CmdletBinding()]
param(
    [string]$CudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5",
    [switch]$PersistUserEnv
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$nvccPath = Join-Path $CudaRoot "bin\nvcc.exe"
if (-not (Test-Path $nvccPath)) {
    throw "CUDA 13.5 nvcc.exe not found at: $nvccPath"
}

$binDir = Join-Path $CudaRoot "bin"
$binX64Dir = Join-Path $CudaRoot "bin\x64"
$libnvvpDir = Join-Path $CudaRoot "libnvvp"

$env:CUDA_PATH = $CudaRoot
$env:CUDA_PATH_V13_5 = $CudaRoot
$env:CUDACXX = $nvccPath

# Prepend v13.5 bin paths while deduplicating older CUDA paths in current session
$pathParts = ($env:PATH -split ";") | Where-Object { $_ -and ($_ -notlike "*NVIDIA GPU Computing Toolkit\CUDA\v*") }
$newPrefix = @($binDir, $binX64Dir)
if (Test-Path $libnvvpDir) {
    $newPrefix += $libnvvpDir
}
$env:PATH = (($newPrefix + $pathParts) -join ";")

if ($PersistUserEnv) {
    [Environment]::SetEnvironmentVariable("CUDA_PATH", $CudaRoot, "User")
    [Environment]::SetEnvironmentVariable("CUDA_PATH_V13_5", $CudaRoot, "User")
    [Environment]::SetEnvironmentVariable("CUDACXX", $nvccPath, "User")

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $userParts = @()
    if ($userPath) {
        $userParts = ($userPath -split ";") | Where-Object { $_ -and ($_ -notlike "*NVIDIA GPU Computing Toolkit\CUDA\v*") }
    }
    $updatedUserPath = (($newPrefix + $userParts) -join ";")
    [Environment]::SetEnvironmentVariable("Path", $updatedUserPath, "User")
    Write-Output "[INFO] Persisted CUDA 13.5 to User environment variables. Restart terminals to apply globally."
}

Write-Output "[INFO] Active CUDA_PATH = $env:CUDA_PATH"
& $nvccPath --version
