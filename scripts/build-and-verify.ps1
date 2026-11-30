<#
.SYNOPSIS
    Builds with CUDA 13.5, audits required PTX instructions, and runs verification/benchmarks.
.DESCRIPTION
    Requires CMake 3.28+, Ninja, CUDA Toolkit 13.5, and on Windows the Visual Studio
    C++ x64 toolset plus a Windows SDK. All process environment changes are restored.
.EXAMPLE
    .\scripts\build-and-verify.ps1 -SkipRun
    .\scripts\build-and-verify.ps1 -CudaRoot 'D:\CUDA\v13.5' -Jobs 4
    .\scripts\build-and-verify.ps1 -StrictSm86Only -BuildDir build-sm86
#>
[CmdletBinding()]
param(
    [ValidateNotNullOrEmpty()]
    [string]$BuildDir = 'build-cuda135',
    [string]$CudaRoot = '',
    [ValidateRange(1, 2147483647)]
    [int]$Jobs = 4,
    [switch]$StrictSm86Only,
    [switch]$SkipRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$runningOnWindows = [Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT

function Invoke-CheckedNative {
    param([string]$FilePath, [string[]]$Arguments, [string]$Description)

    $oldErrorActionPreference = $ErrorActionPreference
    try {
        # Check native exit codes ourselves. This also permits successful nvcc/
        # CMake commands to write diagnostics to stderr under PowerShell 5.1.
        $ErrorActionPreference = 'Continue'
        $PSNativeCommandUseErrorActionPreference = $false
        $global:LASTEXITCODE = $null
        & $FilePath @Arguments 2>&1 | ForEach-Object { Write-Output ([string]$_) }
        $nativeExitCode = $global:LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $oldErrorActionPreference
    }
    if ($null -eq $nativeExitCode) {
        throw "$Description could not be launched: $FilePath"
    }
    if ($nativeExitCode -ne 0) {
        $failure = New-Object System.InvalidOperationException "$Description failed with exit code $nativeExitCode."
        $failure.Data['NativeExitCode'] = $nativeExitCode
        throw $failure
    }
}

function Get-RequiredApplication {
    param([string]$Name, [string]$Hint)

    $command = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $command) { throw "$Name was not found on PATH. $Hint" }
    return $command.Source
}

function Initialize-MsvcEnvironment {
    $existingCl = Get-Command cl.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $existingCl -and $env:VSCMD_ARG_TGT_ARCH -eq 'x64') {
        Write-Output '[INFO] Using the active Visual Studio x64 developer environment.'
    }
    else {
        $vswhereCommand = Get-Command vswhere.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        $vswhere = if ($null -ne $vswhereCommand) { $vswhereCommand.Source } else { $null }
        $programFilesX86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)', 'Process')
        if (-not $vswhere -and -not [string]::IsNullOrWhiteSpace($programFilesX86)) {
            $vswhere = Join-Path $programFilesX86 'Microsoft Visual Studio\Installer\vswhere.exe'
        }
        if (-not $vswhere -or -not (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
            throw ('Visual Studio discovery (vswhere.exe) was not found. Install Visual Studio 2022 ' +
                'Build Tools with Desktop development with C++, the MSVC x64 toolset and Windows SDK, ' +
                'or run this script from an initialized x64 Native Tools shell.')
        }

        $vsPaths = @(Invoke-CheckedNative -FilePath $vswhere -Arguments @(
            '-latest', '-products', '*', '-requires',
            'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath'
        ) -Description 'Visual Studio discovery' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
        if ($vsPaths.Count -ne 1) {
            throw ('A Visual Studio installation with the MSVC C++ x64 toolset was not found. ' +
                'Add Desktop development with C++ and a Windows SDK using Visual Studio Installer.')
        }
        $vsPath = $vsPaths[0].Trim()
        $devShellDll = Join-Path $vsPath 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll'
        if (-not (Test-Path -LiteralPath $devShellDll -PathType Leaf)) {
            throw "Visual Studio Developer PowerShell is missing: $devShellDll. Repair the C++ Build Tools installation."
        }
        Import-Module $devShellDll -ErrorAction Stop
        Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
    }

    Get-RequiredApplication -Name 'cl.exe' -Hint 'Install the MSVC C++ x64 toolset in Visual Studio Installer.' | Out-Null
    Get-RequiredApplication -Name 'link.exe' -Hint 'Install the MSVC C++ x64 toolset in Visual Studio Installer.' | Out-Null
    Get-RequiredApplication -Name 'rc.exe' -Hint 'Install a Windows SDK in Visual Studio Installer.' | Out-Null
}

function Assert-PtxInstruction {
    param([string]$Path, [string]$Pattern, [string]$Label)

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "PTX audit failed: required output is missing: $Path"
    }
    $ptx = [string](Get-Content -LiteralPath $Path -Raw)
    # Ignore comments so a mention of an instruction cannot satisfy the audit.
    $ptx = [regex]::Replace($ptx, '(?s)/\*.*?\*/|(?m)//[^\r\n]*', '')
    $instructionPrefix = '(?m)^\s*(?:@!?%[\w$]+[ \t]+)?'
    $count = [regex]::Matches($ptx, $instructionPrefix + $Pattern).Count
    Write-Output "[AUDIT] $(Split-Path -Leaf $Path) -> $Label=$count"
    if ($count -eq 0) {
        throw "PTX audit failed: $Label is absent from $Path. Inspect the compiler output and generated PTX."
    }
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$originalEnvironment = [Environment]::GetEnvironmentVariables('Process')
$locationPushed = $false
try {
    Push-Location -LiteralPath $repoRoot
    $locationPushed = $true
    if ($runningOnWindows) {
        if (-not [Environment]::Is64BitProcess) {
            throw 'Use 64-bit Windows PowerShell or PowerShell 7 to build with the MSVC x64 toolset.'
        }
        Initialize-MsvcEnvironment
    }

    # Select CUDA after DevShell, which can otherwise change PATH precedence.
    $cudaArguments = @{}
    if (-not [string]::IsNullOrWhiteSpace($CudaRoot)) { $cudaArguments.CudaRoot = $CudaRoot }
    & (Join-Path $PSScriptRoot 'use-cuda135.ps1') @cudaArguments

    $cmake = Get-RequiredApplication -Name 'cmake' -Hint 'Install CMake 3.28+ and add its bin directory to PATH.'
    $ninja = Get-RequiredApplication -Name 'ninja' -Hint 'Install Ninja, or the C++ CMake tools component in Visual Studio Installer, and add it to PATH.'
    $cmakeVersion = @(Invoke-CheckedNative -FilePath $cmake -Arguments @('--version') -Description 'CMake version check') -join [Environment]::NewLine
    if ($cmakeVersion -notmatch '(?m)^cmake version (\d+\.\d+(?:\.\d+)?)' -or [version]$Matches[1] -lt [version]'3.28') {
        throw "CMake 3.28+ is required. Check the CMake installation selected by PATH: $cmake"
    }
    Invoke-CheckedNative -FilePath $ninja -Arguments @('--version') -Description 'Ninja version check'

    $buildPath = if ([IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $repoRoot $BuildDir }
    $buildPath = [IO.Path]::GetFullPath($buildPath)
    $includeOtherArchitectures = if ($StrictSm86Only) { 'OFF' } else { 'ON' }
    Write-Output "[INFO] Build directory: $buildPath; parallel jobs: $Jobs; strict sm_86 only: $([bool]$StrictSm86Only)"
    $configureArguments = @(
        '-S', $repoRoot, '-B', $buildPath, '-G', 'Ninja',
        '-DCMAKE_BUILD_TYPE=Release',
        "-DCMAKE_CUDA_COMPILER=$env:CUDACXX",
        "-DCUDAToolkit_ROOT=$env:CUDA_PATH",
        "-DCMAKE_MAKE_PROGRAM=$ninja",
        '-DRTX3080_ENABLE_VOLTA_V100=OFF',
        "-DRTX3080_INCLUDE_SERVER_T4=$includeOtherArchitectures",
        "-DRTX3080_INCLUDE_HOST_BLACKWELL=$includeOtherArchitectures"
    )
    Invoke-CheckedNative -FilePath $cmake -Arguments $configureArguments -Description 'CMake configure'
    Invoke-CheckedNative -FilePath $cmake -Arguments @('--build', $buildPath, '--parallel', [string]$Jobs) -Description 'CMake build'
    Invoke-CheckedNative -FilePath $cmake -Arguments @('--build', $buildPath, '--target', 'inspect_sm86_ptx', '--parallel', [string]$Jobs) -Description 'PTX generation'

    $ptxDirectory = Join-Path $buildPath 'sm86_ptx'
    $audits = @(
        @{ File = 'gemm_ampere_wmma_async.sm_86.ptx'; Pattern = 'cp\.async\.'; Label = 'cp.async' },
        @{ File = 'gemm_ampere_wmma_async.sm_86.ptx'; Pattern = '(?:wmma\.)?mma\.sync\.'; Label = '(wmma.)mma.sync' },
        @{ File = 'memory_bound_ampere.sm_86.ptx'; Pattern = 'ld\.global(?:\.nc)?\.v4\.(?:f32|b32|u32)\b'; Label = '128-bit ld.global(.nc).v4' },
        @{ File = 'warp_compute_cuda135.sm_86.ptx'; Pattern = 'shfl\.sync\.'; Label = 'shfl.sync' },
        @{ File = 'w4a16_gemm_ampere.sm_86.ptx'; Pattern = '(?:wmma\.)?mma\.sync\.'; Label = '(wmma.)mma.sync' },
        @{ File = 'flash_attention2_ampere.sm_86.ptx'; Pattern = 'shfl\.sync\.bfly\.'; Label = 'shfl.sync.bfly' },
        @{ File = 'tensorcore_compat_nvfp4.sm_86.ptx'; Pattern = '(?:wmma\.)?mma\.sync\.'; Label = '(wmma.)mma.sync' }
    )
    if (-not $StrictSm86Only) {
        $fp4Pattern = 'cvt\.rn(?:\.satfinite)?\.(?:e2m1x2|f16x2\.e2m1x2)\b'
        $audits += @(
            @{ File = 'nvfp4_bridge_blackwell.sm_120a.ptx'; Pattern = $fp4Pattern; Label = 'native e2m1x2 cvt' },
            @{ File = 'tensorcore_compat_nvfp4.sm_120a.ptx'; Pattern = $fp4Pattern; Label = 'native e2m1x2 cvt' },
            @{ File = 'tensorcore_compat_nvfp4.sm_120a.ptx'; Pattern = '(?:wmma\.)?mma\.sync\.'; Label = '(wmma.)mma.sync' }
        )
    }
    foreach ($audit in $audits) {
        Assert-PtxInstruction -Path (Join-Path $ptxDirectory $audit.File) -Pattern $audit.Pattern -Label $audit.Label
    }

    if ($SkipRun) {
        Write-Output '[INFO] Build and PTX audit completed. GPU verification/benchmarks skipped (-SkipRun).'
    }
    else {
        $executableName = if ($runningOnWindows) { 'rtx3080_kernel_suite.exe' } else { 'rtx3080_kernel_suite' }
        $exePath = Join-Path $buildPath $executableName
        if (-not (Test-Path -LiteralPath $exePath -PathType Leaf)) {
            throw "The built kernel suite was not found: $exePath"
        }
        $reportPath = Join-Path $buildPath 'benchmark_report.json'
        Invoke-CheckedNative -FilePath $exePath -Arguments @('--report', $reportPath) -Description 'Kernel verification/benchmarks'
        Write-Output "[INFO] Verification/benchmarks passed. Report: $reportPath"
    }
}
finally {
    try {
        $currentEnvironment = [Environment]::GetEnvironmentVariables('Process')
        foreach ($name in $currentEnvironment.Keys) {
            if (-not $originalEnvironment.Contains($name)) {
                Remove-Item -LiteralPath "Env:$name" -ErrorAction Stop
            }
        }
        foreach ($entry in $originalEnvironment.GetEnumerator()) {
            if (-not $currentEnvironment.Contains($entry.Key) -or $currentEnvironment[$entry.Key] -cne $entry.Value) {
                [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
            }
        }
    }
    finally {
        if ($locationPushed) { Pop-Location }
    }
}
