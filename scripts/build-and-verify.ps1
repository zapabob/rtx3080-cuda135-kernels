<#
.SYNOPSIS
    Configures, builds, audits the generated PTX, and runs the benchmarks using CUDA 13.5.
#>
[CmdletBinding()]
param(
    [string]$BuildDir = "build-cuda135",
    [switch]$StrictSm86Only,
    [switch]$SkipRun,
    [string]$DevicePci,
    [ValidateRange(1, 64)]
    [int]$BuildJobs = 12
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    & (Join-Path $PSScriptRoot "use-cuda135.ps1")

    # Import MSVC x64 developer environment
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) {
        throw "Visual Studio C++ x64 toolset not found."
    }
    $devShellDll = Join-Path $vsPath "Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    Import-Module $devShellDll
    Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64" | Out-Null

    # Re-apply CUDA 13.5 PATH precedence after DevShell
    & (Join-Path $PSScriptRoot "use-cuda135.ps1") | Out-Null

    $cudaCompiler = "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe"
    $includeOtherArchitectures = if ($StrictSm86Only) { "OFF" } else { "ON" }

    New-Item -ItemType Directory -Force -Path (Join-Path $BuildDir "CMakeFiles\pkgRedirects") | Out-Null

    cmake -S . -B $BuildDir -G Ninja `
        -DCMAKE_BUILD_TYPE=Release `
        "-DCMAKE_CUDA_COMPILER=$cudaCompiler" `
        "-DRTX3080_INCLUDE_HOST_BLACKWELL=$includeOtherArchitectures" `
        "-DRTX3080_INCLUDE_SERVER_T4=$includeOtherArchitectures"
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }

    cmake --build $BuildDir --parallel $BuildJobs
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)" }

    cmake --build $BuildDir --target inspect_sm86_ptx --parallel $BuildJobs
    if ($LASTEXITCODE -ne 0) { throw "CMake sm_86 PTX generation failed ($LASTEXITCODE)" }

    Write-Output "[INFO] Auditing generated sm_86 & sm_120a PTX instructions..."
    $gemmPtx = Join-Path $BuildDir "sm86_ptx\gemm_ampere_wmma_async.sm_86.ptx"
    $memPtx = Join-Path $BuildDir "sm86_ptx\memory_bound_ampere.sm_86.ptx"
    $warpPtx = Join-Path $BuildDir "sm86_ptx\warp_compute_cuda135.sm_86.ptx"
    $w4Ptx = Join-Path $BuildDir "sm86_ptx\w4a16_gemm_ampere.sm_86.ptx"
    $faPtx = Join-Path $BuildDir "sm86_ptx\flash_attention2_ampere.sm_86.ptx"
    $nvfp4Sm120Ptx = Join-Path $BuildDir "sm86_ptx\nvfp4_bridge_blackwell.sm_120a.ptx"
    $tcSm86Ptx = Join-Path $BuildDir "sm86_ptx\tensorcore_compat_nvfp4.sm_86.ptx"
    $tcSm120Ptx = Join-Path $BuildDir "sm86_ptx\tensorcore_compat_nvfp4.sm_120a.ptx"

    $cpAsyncCount = (Select-String -Path $gemmPtx -Pattern "cp\.async" | Measure-Object).Count
    $mmaCount = (Select-String -Path $gemmPtx -Pattern "mma\.sync" | Measure-Object).Count
    $vecLoadCount = (Select-String -Path $memPtx -Pattern "ld\.global(\.nc)?\.v4\.f32" | Measure-Object).Count
    $shflCount = (Select-String -Path $warpPtx -Pattern "shfl\.sync" | Measure-Object).Count
    $w4MmaCount = (Select-String -Path $w4Ptx -Pattern "mma\.sync" | Measure-Object).Count
    $faShflCount = (Select-String -Path $faPtx -Pattern "shfl\.sync\.bfly" | Measure-Object).Count
    $fp4HwCvtCount = (Select-String -Path $nvfp4Sm120Ptx -Pattern "cvt\.rn(\.satfinite)?\.(e2m1x2|f16x2\.e2m1x2)" | Measure-Object).Count
    $tcSm86MmaCount = (Select-String -Path $tcSm86Ptx -Pattern "mma\.sync" | Measure-Object).Count
    $tcSm120CvtCount = (Select-String -Path $tcSm120Ptx -Pattern "cvt\.rn(\.satfinite)?\.(e2m1x2|f16x2\.e2m1x2)" | Measure-Object).Count
    $tcSm120MmaCount = (Select-String -Path $tcSm120Ptx -Pattern "mma\.sync" | Measure-Object).Count

    Write-Output "[AUDIT] gemm_ampere_wmma_async.sm_86.ptx    -> cp.async=$cpAsyncCount, mma.sync=$mmaCount"
    Write-Output "[AUDIT] memory_bound_ampere.sm_86.ptx       -> ld.global(.nc).v4.f32=$vecLoadCount"
    Write-Output "[AUDIT] warp_compute_cuda135.sm_86.ptx      -> shfl.sync=$shflCount"
    Write-Output "[AUDIT] w4a16_gemm_ampere.sm_86.ptx         -> mma.sync=$w4MmaCount"
    Write-Output "[AUDIT] flash_attention2_ampere.sm_86.ptx   -> shfl.sync.bfly=$faShflCount"
    Write-Output "[AUDIT] nvfp4_bridge_blackwell.sm_120a.ptx  -> native e2m1x2 cvt=$fp4HwCvtCount"
    Write-Output "[AUDIT] tensorcore_compat_nvfp4.sm_86.ptx   -> mma.sync=$tcSm86MmaCount (Ampere 3rd-Gen TC)"
    Write-Output "[AUDIT] tensorcore_compat_nvfp4.sm_120a.ptx -> native e2m1x2 cvt=$tcSm120CvtCount, mma.sync=$tcSm120MmaCount (Blackwell 5th-Gen TC)"

    if (-not $SkipRun) {
        $exePath = Join-Path $BuildDir "rtx3080_kernel_suite.exe"
        $reportPath = Join-Path $BuildDir "benchmark_report.json"
        $runArgs = @("--report", $reportPath)
        if ($DevicePci) { $runArgs += @("--device-pci", $DevicePci) }
        & $exePath @runArgs
        if ($LASTEXITCODE -ne 0) { throw "CUDA kernel verification failed ($LASTEXITCODE)" }
    }
}
finally {
    Pop-Location
}
