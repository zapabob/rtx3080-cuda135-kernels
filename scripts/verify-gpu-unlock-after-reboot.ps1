<#
.SYNOPSIS
    After the Linux USB finishes gpu-unlock and reboots back to Windows, verify the
    result, save it under _docs, and commit/push the evidence to main.
.DESCRIPTION
    Intended to be launched by a logon scheduled task. It reads
    rtx3080-unlock-after.json from the INKLING_MODELS removable NTFS volume,
    compares the Tensor Core FP32-accumulate ratio with the recorded baseline,
    writes a Markdown report, and pushes it to origin/main.
#>
[CmdletBinding()]
param(
    [string]$Repo = 'C:\Users\downl\Desktop\rtx3080-cuda135-kernels',
    [string]$VolumeLabel = 'INKLING_MODELS',
    [string]$ResultName = 'rtx3080-unlock-after.json',
    [int]$WaitSeconds = 600
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$logPath = Join-Path $Repo '_docs\gpu-unlock-watcher.log'
function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date).ToString('o'), $Message
    Add-Content -LiteralPath $logPath -Value $line -Encoding UTF8
    Write-Output $line
}

if (-not (Test-Path -LiteralPath (Join-Path $Repo '.git') -PathType Container)) {
    throw "Repo not found: $Repo"
}

Write-Log 'Watcher started.'

$volume = $null
$deadline = (Get-Date).AddSeconds($WaitSeconds)
while ((Get-Date) -lt $deadline) {
    $volume = Get-Volume -ErrorAction SilentlyContinue |
        Where-Object { $_.FileSystemLabel -eq $VolumeLabel -and $_.DriveType -eq 'Removable' } |
        Select-Object -First 1
    if ($null -ne $volume) { break }
    Start-Sleep -Seconds 10
}
if ($null -eq $volume) { throw "Removable volume '$VolumeLabel' was not found." }

$drive = 'Z:'
& mountvol $drive '/d' 2>$null | Out-Null
& mountvol $drive $volume.UniqueId 2>&1 | Out-Null
if (-not (Test-Path -LiteralPath "$drive\$ResultName" -PathType Leaf)) {
    & mountvol $drive '/d' 2>$null | Out-Null
    throw "Result file $ResultName was not found on $VolumeLabel."
}

$after = Get-Content -LiteralPath "$drive\$ResultName" -Raw | ConvertFrom-Json
& mountvol $drive '/d' 2>$null | Out-Null

$rate = $after.tensorcore_rate
$ratio = [double]$rate.fp32_acc_to_fp16_acc_ratio
$baseline = 0.501
$delta = $ratio - $baseline
$unlocked = $ratio -ge 0.9

$dest = Join-Path $Repo '_docs\2026-11-30_gpu_unlock_after.json'
# The drive is already unmounted; write from the object read above.
$after | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $dest -Encoding UTF8

$report = Join-Path $Repo '_docs\2026-11-30_gpu_unlock_after_report.md'
@(
    '# gpu-unlock 適用後レポート（自動生成）'
    ''
    "- 生成時刻: $((Get-Date).ToString('o'))"
    "- デバイス: $($after.device.name) / $($after.device.compute_capability)"
    "- Before FP32-acc 比率: $baseline"
    "- After FP32-acc 比率: $ratio"
    "- 差分: $delta"
    "- 判定: $(if ($unlocked) { 'FULL-RATE (アンロック成功)' } else { 'HALF-RATE (未解放)' })"
    "- ステータス: $($rate.status_label)"
    ''
    '生データ: `_docs/2026-11-30_gpu_unlock_after.json`'
) | Set-Content -LiteralPath $report -Encoding UTF8

Write-Log "After ratio=$ratio delta=$delta unlocked=$unlocked"

Push-Location $Repo
try {
    git add -- $dest $report $logPath
    $staged = git diff --cached --name-only
    if ($staged) {
        git commit -m 'chore: record automatic gpu-unlock verification after reboot'
        git push origin main
        Write-Log 'Evidence committed and pushed to origin/main.'
    }
    else {
        Write-Log 'No new evidence to commit.'
    }
}
finally {
    Pop-Location
}
