@echo off
setlocal EnableExtensions DisableDelayedExpansion
title GPU Workstation

if not exist "%~dp0Start-GpuWorkstation.ps1" goto missing_files
if not exist "%~dp0scripts\GpuWorkstation.psm1" goto missing_files
if not exist "%~dp0config\gpu-workstation.example.json" goto missing_files

set "GpuPowerShell=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if exist "%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe" set "GpuPowerShell=%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%GpuPowerShell%" goto missing_powershell

"%GpuPowerShell%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-GpuWorkstation.ps1" %*
set "GpuExitCode=%ERRORLEVEL%"
echo.
echo PowerShell finished with exit code %GpuExitCode%.
echo If it failed, copy the ERROR text above or take a screenshot.
pause
exit /b %GpuExitCode%

:missing_files
echo ERROR: This folder does not contain the complete GPU Workstation package.
echo Use Extract All on the ZIP first, then open Start-GpuWorkstation.cmd
echo beside Start-GpuWorkstation.ps1 and the scripts and config folders.
pause
exit /b 1

:missing_powershell
echo ERROR: Windows PowerShell could not be found.
echo Open PowerShell 7 in this folder and run:
echo pwsh -NoProfile -ExecutionPolicy Bypass -File .\Start-GpuWorkstation.ps1
pause
exit /b 1
