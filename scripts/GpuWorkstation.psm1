# Windows PowerShell 5.1 / PowerShell 7. No persistent host changes.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-GpuSetting {
    param([object]$Object, [string]$Name, [object]$Default = $null)
    if ($null -ne $Object) {
        $property = $Object.PSObject.Properties[$Name]
        if ($null -ne $property) { return $property.Value }
    }
    return $Default
}

function Assert-GpuInteger {
    param([object]$Value, [string]$Name, [int]$Minimum, [int]$Maximum)
    $number = 0L
    if ([string]$Value -notmatch '^\d+$' -or
        -not [long]::TryParse([string]$Value, [ref]$number) -or
        $number -lt $Minimum -or $number -gt $Maximum) {
        throw "$Name must be an integer from $Minimum to $Maximum."
    }
}

function Assert-GpuWorkstationConfig {
    param([Parameter(Mandatory = $true)][object]$Config)
    foreach ($name in @('Version', 'NvidiaSmiPath', 'Build', 'Llama', 'Profiles')) {
        if ($null -eq $Config.PSObject.Properties[$name]) { throw "Configuration is missing '$name'." }
    }
    if ($Config.Version -ne 1) { throw 'Unsupported configuration Version; expected 1.' }
    if ([string]::IsNullOrWhiteSpace([string]$Config.NvidiaSmiPath)) { throw 'NvidiaSmiPath must not be empty.' }
    foreach ($name in @('Directory', 'CudaRoot', 'Jobs', 'StrictSm86Only')) {
        if ($null -eq $Config.Build.PSObject.Properties[$name]) { throw "Configuration is missing 'Build.$name'." }
    }
    if ([string]::IsNullOrWhiteSpace([string]$Config.Build.Directory)) { throw 'Build.Directory must not be empty.' }
    Assert-GpuInteger $Config.Build.Jobs 'Build.Jobs' 1 1024
    if ($Config.Build.StrictSm86Only -isnot [bool]) { throw 'Build.StrictSm86Only must be true or false.' }
    foreach ($name in @('ServerPath', 'ModelPath', 'ContextSize', 'GpuLayers', 'Host', 'Port')) {
        if ($null -eq $Config.Llama.PSObject.Properties[$name]) { throw "Configuration is missing 'Llama.$name'." }
    }
    Assert-GpuInteger $Config.Llama.ContextSize 'Llama.ContextSize' 1 2147483647
    Assert-GpuInteger $Config.Llama.GpuLayers 'Llama.GpuLayers' 1 2147483647
    Assert-GpuInteger $Config.Llama.Port 'Llama.Port' 1 65535
    if ($Config.Llama.Host -notin @('127.0.0.1', 'localhost', '::1')) {
        throw 'Llama.Host must be a loopback address: 127.0.0.1, localhost, or ::1.'
    }
    foreach ($name in @('Single', 'Dual', 'VRChat')) {
        $profile = Get-GpuSetting $Config.Profiles $name
        if ($null -eq $profile) { throw "Configuration is missing 'Profiles.$name'." }
        foreach ($field in @('Gpus', 'ReservedGpus', 'ModelPath', 'TensorSplit')) {
            if ($null -eq $profile.PSObject.Properties[$field]) { throw "Configuration is missing 'Profiles.$name.$field'." }
        }
        foreach ($field in @('Gpus', 'ReservedGpus', 'TensorSplit')) {
            if ($profile.$field -isnot [System.Array]) { throw "Profiles.$name.$field must be a JSON array." }
        }
        $requiredCount = 1
        if ($name -eq 'Dual') { $requiredCount = 2 }
        if (@($profile.Gpus).Count -ne $requiredCount) { throw "Profiles.$name.Gpus must contain $requiredCount GPU selector(s)." }
        if ($name -eq 'VRChat' -and @($profile.ReservedGpus).Count -eq 0) {
            throw 'Profiles.VRChat.ReservedGpus must identify the GPU reserved for VRChat.'
        }
        foreach ($selector in @($profile.Gpus) + @($profile.ReservedGpus)) {
            if ($selector -isnot [string] -or [string]::IsNullOrWhiteSpace($selector)) {
                throw "Profiles.$name GPU selectors must be nonempty strings (UUID, index, or name)."
            }
        }
        $contextSize = Get-GpuSetting $profile 'ContextSize' $Config.Llama.ContextSize
        Assert-GpuInteger $contextSize "Profiles.$name.ContextSize" 1 2147483647
        $layers = Get-GpuSetting $profile 'GpuLayers' $Config.Llama.GpuLayers
        Assert-GpuInteger $layers "Profiles.$name.GpuLayers" 1 2147483647
        if (@($profile.TensorSplit).Count -gt 0) {
            if ($name -ne 'Dual' -or @($profile.TensorSplit).Count -ne 2) {
                throw "Profiles.$name.TensorSplit must be empty, or two positive numbers for Dual."
            }
            foreach ($weight in $profile.TensorSplit) {
                $parsed = 0.0
                if (-not [double]::TryParse([string]$weight, [Globalization.NumberStyles]::Float,
                        [Globalization.CultureInfo]::InvariantCulture, [ref]$parsed) -or
                    [double]::IsNaN($parsed) -or [double]::IsInfinity($parsed) -or $parsed -le 0) {
                    throw 'TensorSplit weights must be finite positive numbers.'
                }
            }
        }
    }
}

function Remove-GpuOuterQuotes {
    param([AllowEmptyString()][string]$Value)
    $value = $Value.Trim()
    if ($value.Length -ge 2) {
        $first = $value[0]
        $last = $value[$value.Length - 1]
        if (($first -eq [char]34 -and $last -eq [char]34) -or
            ($first -eq [char]39 -and $last -eq [char]39)) {
            return $value.Substring(1, $value.Length - 2)
        }
    }
    return $value
}

function Resolve-GpuPath {
    param([Parameter(Mandatory = $true)][string]$Path, [Parameter(Mandatory = $true)][string]$BaseDirectory)
    $unquoted = Remove-GpuOuterQuotes $Path
    if ([string]::IsNullOrWhiteSpace($unquoted)) { throw 'A file or directory path must not be empty.' }
    $expanded = [Environment]::ExpandEnvironmentVariables($unquoted)
    if (-not [IO.Path]::IsPathRooted($expanded)) { $expanded = Join-Path $BaseDirectory $expanded }
    return [IO.Path]::GetFullPath($expanded)
}

function Get-GpuConfigDirectory {
    param([object]$Config, [string]$RepositoryRoot)
    return [string](Get-GpuSetting $Config '_ConfigDirectory' $RepositoryRoot)
}

function Read-GpuWorkstationConfig {
    [CmdletBinding()]
    param([Parameter(Mandatory = $true)][string]$Path, [Parameter(Mandatory = $true)][string]$RepositoryRoot)
    $fullPath = Resolve-GpuPath $Path $RepositoryRoot
    if (-not (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
        throw "Configuration not found: $fullPath. Run Start-GpuWorkstation.ps1 -Action Configure."
    }
    try { $config = Get-Content -LiteralPath $fullPath -Raw -Encoding UTF8 | ConvertFrom-Json }
    catch { throw "Invalid JSON configuration '$fullPath': $($_.Exception.Message)" }
    Assert-GpuWorkstationConfig $config
    $config | Add-Member -NotePropertyName '_ConfigDirectory' -NotePropertyValue (Split-Path -Parent $fullPath) -Force
    $config | Add-Member -NotePropertyName '_ConfigPath' -NotePropertyValue $fullPath -Force
    return $config
}

function Resolve-GpuExecutable {
    param([string]$Path, [string]$BaseDirectory, [string]$Description = 'Executable')
    if ([string]::IsNullOrWhiteSpace($Path)) { throw "$Description is not configured. Run -Action Configure first." }
    $Path = Remove-GpuOuterQuotes $Path
    if ([string]::IsNullOrWhiteSpace($Path)) { throw "$Description is not configured. Run -Action Configure first." }
    if ([IO.Path]::IsPathRooted($Path) -or $Path.Contains('\') -or $Path.Contains('/')) {
        $candidate = Resolve-GpuPath $Path $BaseDirectory
        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { throw "$Description not found: $candidate" }
        return $candidate
    }
    $command = Get-Command -Name $Path -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $command) { throw "$Description '$Path' was not found on PATH." }
    return $command.Source
}

function Get-GpuPowerShellExecutable {
    $engineName = 'pwsh'
    if ([Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT) {
        $engineName = 'pwsh.exe'
        if ($PSVersionTable.PSEdition -eq 'Desktop') { $engineName = 'powershell.exe' }
    }
    return (Join-Path $PSHOME $engineName)
}

function ConvertTo-GpuNativeArgument {
    # CommandLineToArgvW / C runtime quoting, also used by .NET on Unix.
    # Arguments are never passed to cmd.exe or a shell for interpretation.
    param([AllowEmptyString()][string]$Value)
    if ($null -eq $Value) { $Value = '' }
    if ($Value.IndexOf([char]0) -ge 0) { throw 'Native arguments must not contain a NUL character.' }
    $builder = New-Object Text.StringBuilder
    [void]$builder.Append('"')
    $slashes = 0
    foreach ($character in $Value.ToCharArray()) {
        if ($character -eq '\') { $slashes++; continue }
        if ($character -eq '"') {
            [void]$builder.Append(('\' * (2 * $slashes + 1)))
            [void]$builder.Append('"')
        }
        else {
            [void]$builder.Append(('\' * $slashes))
            [void]$builder.Append($character)
        }
        $slashes = 0
    }
    [void]$builder.Append(('\' * (2 * $slashes)))
    [void]$builder.Append('"')
    return $builder.ToString()
}

function New-GpuProcessStartInfo {
    param([string]$Executable, [string[]]$Arguments, [string]$WorkingDirectory, [hashtable]$Environment = @{})
    $start = New-Object Diagnostics.ProcessStartInfo
    $start.FileName = $Executable
    $start.Arguments = (@($Arguments | ForEach-Object { ConvertTo-GpuNativeArgument $_ }) -join ' ')
    $start.WorkingDirectory = $WorkingDirectory
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.CreateNoWindow = $false
    foreach ($key in $Environment.Keys) {
        if ($null -eq $Environment[$key]) { $start.EnvironmentVariables.Remove([string]$key) }
        else { $start.EnvironmentVariables[[string]$key] = [string]$Environment[$key] }
    }
    return $start
}

function Invoke-GpuCapturedProcess {
    param([string]$Executable, [string[]]$Arguments, [string]$WorkingDirectory)
    $process = New-Object Diagnostics.Process
    $process.StartInfo = New-GpuProcessStartInfo $Executable $Arguments $WorkingDirectory
    $started = $false
    try {
        $started = $process.Start()
        if (-not $started) { throw "Could not start: $Executable" }
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit(15000)) {
            $process.Kill()
            throw "Process timed out after 15 seconds: $Executable"
        }
        return [pscustomobject]@{
            ExitCode = $process.ExitCode
            StdOut = $stdout.GetAwaiter().GetResult()
            StdErr = $stderr.GetAwaiter().GetResult()
        }
    }
    finally {
        if ($started) {
            try { if (-not $process.HasExited) { $process.Kill(); $process.WaitForExit() } }
            catch { Write-Warning "Could not stop the discovery child: $($_.Exception.Message)" }
        }
        $process.Dispose()
    }
}

function Get-GpuInventory {
    [CmdletBinding()]
    param([string]$NvidiaSmiPath = 'nvidia-smi')
    $executable = Resolve-GpuExecutable $NvidiaSmiPath (Get-Location).Path 'nvidia-smi'
    $result = Invoke-GpuCapturedProcess $executable @(
        '--query-gpu=index,uuid,name,memory.total,memory.free,driver_version',
        '--format=csv,noheader,nounits'
    ) (Get-Location).Path
    if ($result.ExitCode -ne 0) { throw "nvidia-smi failed (exit $($result.ExitCode)): $($result.StdErr.Trim())" }
    if ([string]::IsNullOrWhiteSpace($result.StdOut)) { throw 'nvidia-smi reported no GPUs.' }
    $rows = @($result.StdOut | ConvertFrom-Csv -Header @('Index', 'Uuid', 'Name', 'MemoryTotalMiB', 'MemoryFreeMiB', 'DriverVersion'))
    $seenUuids = @{}
    $seenIndexes = @{}
    foreach ($row in $rows) {
        $index = 0
        $uuid = ([string]$row.Uuid).Trim()
        if (-not [int]::TryParse(([string]$row.Index).Trim(), [ref]$index) -or $index -lt 0 -or
            $uuid -notmatch '^GPU-[A-Za-z0-9-]+$' -or [string]::IsNullOrWhiteSpace([string]$row.Name)) {
            throw 'nvidia-smi returned an invalid GPU inventory row.'
        }
        if ($seenUuids.ContainsKey($uuid) -or $seenIndexes.ContainsKey($index)) { throw 'nvidia-smi returned duplicate GPU identities.' }
        $seenUuids[$uuid] = $true
        $seenIndexes[$index] = $true
        $total = 0
        $free = 0
        $totalValue = $null
        $freeValue = $null
        if ([int]::TryParse(([string]$row.MemoryTotalMiB).Trim(), [ref]$total)) { $totalValue = $total }
        if ([int]::TryParse(([string]$row.MemoryFreeMiB).Trim(), [ref]$free)) { $freeValue = $free }
        [pscustomobject]@{
            Index = $index
            Uuid = $uuid
            Name = ([string]$row.Name).Trim()
            MemoryTotalMiB = $totalValue
            MemoryFreeMiB = $freeValue
            DriverVersion = ([string]$row.DriverVersion).Trim()
        }
    }
}

function Resolve-GpuSelector {
    param([string]$Selector, [object[]]$Inventory)
    $selectorValue = $Selector.Trim()
    if ($selectorValue -match '^\d+$') { $matches = @($Inventory | Where-Object { [string]$_.Index -eq $selectorValue }) }
    elseif ($selectorValue -match '^GPU-') { $matches = @($Inventory | Where-Object { $_.Uuid -ieq $selectorValue }) }
    else {
        $matches = @($Inventory | Where-Object { $_.Name -ieq $selectorValue })
        if ($matches.Count -eq 0) {
            $matches = @($Inventory | Where-Object { $_.Name.IndexOf($selectorValue, [StringComparison]::OrdinalIgnoreCase) -ge 0 })
        }
    }
    if ($matches.Count -eq 0) { throw "GPU selector '$Selector' did not match any GPU. Run -Action Doctor and use a full UUID." }
    if ($matches.Count -gt 1) { throw "GPU selector '$Selector' is ambiguous ($($matches.Count) matches). Use a full UUID." }
    return $matches[0]
}

function Resolve-GpuSelection {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)][object]$Config,
        [ValidateSet('Single', 'Dual', 'VRChat')][string]$Profile = 'Single',
        [Parameter(Mandatory = $true)][AllowEmptyCollection()][object[]]$Inventory,
        [string[]]$Gpu
    )
    Assert-GpuWorkstationConfig $Config
    if ($Inventory.Count -eq 0) { throw 'No GPUs are available.' }
    $profileConfig = Get-GpuSetting $Config.Profiles $Profile
    $selectors = @($profileConfig.Gpus)
    if ($null -ne $Gpu -and $Gpu.Count -gt 0) {
        $selectors = @($Gpu | ForEach-Object { $_ -split ',' | ForEach-Object { $_.Trim() } })
    }
    $requiredCount = 1
    if ($Profile -eq 'Dual') { $requiredCount = 2 }
    if ($selectors.Count -ne $requiredCount) { throw "$Profile requires $requiredCount GPU selector(s); received $($selectors.Count)." }
    $chosen = @()
    foreach ($selector in $selectors) {
        if ([string]::IsNullOrWhiteSpace($selector)) { throw 'GPU selectors must not be empty.' }
        $device = Resolve-GpuSelector $selector $Inventory
        if (@($chosen | Where-Object { $_.Uuid -ieq $device.Uuid }).Count -gt 0) { throw "The same GPU was selected twice: $($device.Uuid)" }
        $chosen += $device
    }
    $reserved = @()
    foreach ($selector in $profileConfig.ReservedGpus) {
        $device = Resolve-GpuSelector $selector $Inventory
        if (@($chosen | Where-Object { $_.Uuid -ieq $device.Uuid }).Count -gt 0) {
            throw "GPU $($device.Uuid) is reserved by profile $Profile and cannot also run the workload."
        }
        $reserved += $device
    }
    return [pscustomobject]@{ Gpus = @($chosen); ReservedGpus = @($reserved); Profile = $profileConfig }
}

function Get-GpuSuiteExecutable {
    param([object]$Config, [string]$RepositoryRoot)
    $base = Get-GpuConfigDirectory $Config $RepositoryRoot
    $directory = Resolve-GpuPath $Config.Build.Directory $base
    foreach ($relativePath in @('rtx3080_kernel_suite.exe', 'Release/rtx3080_kernel_suite.exe', 'rtx3080_kernel_suite')) {
        $candidate = Join-Path $directory $relativePath
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
    throw "Kernel suite not found in '$directory'. Run Start-GpuWorkstation.ps1 -Action Build first."
}

function New-GpuWorkstationPlan {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)][ValidateSet('Build', 'Verify', 'Benchmark', 'Llm')][string]$Action,
        [ValidateSet('Single', 'Dual', 'VRChat')][string]$Profile = 'Single',
        [Parameter(Mandatory = $true)][object]$Config,
        [Parameter(Mandatory = $true)][string]$RepositoryRoot,
        [string[]]$Gpu,
        [string]$ModelPath,
        [AllowEmptyCollection()][object[]]$Inventory
    )
    Assert-GpuWorkstationConfig $Config
    $root = [IO.Path]::GetFullPath($RepositoryRoot)
    $base = Get-GpuConfigDirectory $Config $root
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fff') + '-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
    if ($Action -eq 'Build') {
        $engine = Get-GpuPowerShellExecutable
        $scriptPath = Join-Path $root 'scripts/build-and-verify.ps1'
        if (-not (Test-Path -LiteralPath $scriptPath -PathType Leaf)) { throw "Build script not found: $scriptPath" }
        $arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $scriptPath,
            '-SkipRun', '-BuildDir', (Resolve-GpuPath $Config.Build.Directory $base), '-Jobs', [string]$Config.Build.Jobs)
        if (-not [string]::IsNullOrWhiteSpace([string]$Config.Build.CudaRoot)) {
            $arguments += @('-CudaRoot', (Resolve-GpuPath $Config.Build.CudaRoot $base))
        }
        if ($Config.Build.StrictSm86Only) { $arguments += '-StrictSm86Only' }
        return [pscustomobject]@{
            Action = $Action; Purpose = 'Build CUDA kernel suite'; Executable = $engine; Arguments = [string[]]$arguments
            Environment = @{}; WorkingDirectory = $root; LogPath = (Join-Path $root "logs/build-$stamp.log")
            ReportPath = $null; GpuUuids = @(); ReservedGpuUuids = @()
        }
    }
    if (-not $PSBoundParameters.ContainsKey('Inventory')) {
        $smi = Resolve-GpuExecutable $Config.NvidiaSmiPath $base 'nvidia-smi'
        $Inventory = @(Get-GpuInventory -NvidiaSmiPath $smi)
    }
    $selection = Resolve-GpuSelection -Config $Config -Profile $Profile -Inventory $Inventory -Gpu $Gpu
    $reservedIds = @($selection.ReservedGpus | ForEach-Object { $_.Uuid })
    if ($Action -in @('Verify', 'Benchmark')) {
        $executable = Get-GpuSuiteExecutable $Config $root
        foreach ($device in $selection.Gpus) {
            $filePrefix = "$($Action.ToLowerInvariant())-$stamp-gpu$($device.Index)"
            $reportPath = Join-Path $root "reports/$filePrefix.json"
            $arguments = @('--device', '0')
            if ($Action -eq 'Verify') { $arguments += '--verify-only' }
            $arguments += @('--report', $reportPath)
            [pscustomobject]@{
                Action = $Action; Purpose = "$Action on $($device.Name) ($($device.Uuid))"
                Executable = $executable; Arguments = [string[]]$arguments
                Environment = @{ CUDA_VISIBLE_DEVICES = $device.Uuid; CUDA_DEVICE_ORDER = 'PCI_BUS_ID' }
                WorkingDirectory = $root; LogPath = (Join-Path $root "logs/$filePrefix.log")
                ReportPath = $reportPath; GpuUuids = @($device.Uuid); ReservedGpuUuids = $reservedIds
            }
        }
        return
    }
    $server = Resolve-GpuExecutable $Config.Llama.ServerPath $base 'Llama.ServerPath'
    $model = $ModelPath
    if ([string]::IsNullOrWhiteSpace($model)) { $model = [string]$selection.Profile.ModelPath }
    if ([string]::IsNullOrWhiteSpace($model) -and $Profile -eq 'VRChat') {
        throw 'Set Profiles.VRChat.ModelPath to a GGUF that fits the LLM GPU, or pass -ModelPath explicitly. Configure prompts for this separate model.'
    }
    if ([string]::IsNullOrWhiteSpace($model)) { $model = [string]$Config.Llama.ModelPath }
    if ([string]::IsNullOrWhiteSpace($model)) { throw 'No local GGUF model is configured. Run -Action Configure or pass -ModelPath.' }
    $model = Resolve-GpuPath $model $base
    if (-not (Test-Path -LiteralPath $model -PathType Leaf)) { throw "GGUF model not found: $model" }
    if ([IO.Path]::GetExtension($model) -ine '.gguf') { throw "Expected a local .gguf model: $model" }
    $gpuIds = @($selection.Gpus | ForEach-Object { $_.Uuid })
    $cudaDevices = @()
    for ($index = 0; $index -lt $gpuIds.Count; $index++) { $cudaDevices += "CUDA$index" }
    $mode = 'none'
    if ($gpuIds.Count -gt 1) { $mode = 'layer' }
    $layers = Get-GpuSetting $selection.Profile 'GpuLayers' $Config.Llama.GpuLayers
    $contextSize = Get-GpuSetting $selection.Profile 'ContextSize' $Config.Llama.ContextSize
    $arguments = @('--model', $model, '--ctx-size', [string]$contextSize,
        '--n-gpu-layers', [string]$layers, '--host', [string]$Config.Llama.Host, '--port', [string]$Config.Llama.Port,
        '--device', ($cudaDevices -join ','), '--main-gpu', '0', '--split-mode', $mode)
    if (@($selection.Profile.TensorSplit).Count -gt 0) {
        $weights = @($selection.Profile.TensorSplit | ForEach-Object { ([double]$_).ToString('G', [Globalization.CultureInfo]::InvariantCulture) })
        $arguments += @('--tensor-split', ($weights -join ','))
    }
    $childEnvironment = @{ CUDA_VISIBLE_DEVICES = ($gpuIds -join ','); CUDA_DEVICE_ORDER = 'PCI_BUS_ID' }
    # Keep inherited llama environment settings from silently overriding this plan,
    # selecting a remote model/RPC server, or binding a non-loopback address.
    foreach ($variable in Get-ChildItem Env:) {
        if ($variable.Name -like 'LLAMA_ARG_*') { $childEnvironment[$variable.Name] = $null }
    }
    $childEnvironment['LLAMA_ARG_OFFLINE'] = '1'
    return [pscustomobject]@{
        Action = $Action; Purpose = "Existing llama-server ($Profile profile)"; Executable = $server; Arguments = [string[]]$arguments
        Environment = $childEnvironment; WorkingDirectory = $root; LogPath = (Join-Path $root "logs/llm-$($Profile.ToLowerInvariant())-$stamp.log")
        ReportPath = $null; GpuUuids = $gpuIds; ReservedGpuUuids = $reservedIds
    }
}

function Invoke-GpuWorkstationPlan {
    [CmdletBinding()]
    param([Parameter(Mandatory = $true)][object]$Plan, [switch]$DryRun)
    $display = [ordered]@{
        Purpose = (Get-GpuSetting $Plan 'Purpose' 'GPU workload')
        Executable = $Plan.Executable
        Arguments = @($Plan.Arguments)
        Environment = $Plan.Environment
        WorkingDirectory = $Plan.WorkingDirectory
        GpuUuids = @(Get-GpuSetting $Plan 'GpuUuids' @())
        ReservedGpuUuids = @(Get-GpuSetting $Plan 'ReservedGpuUuids' @())
        LogPath = (Get-GpuSetting $Plan 'LogPath')
        ReportPath = (Get-GpuSetting $Plan 'ReportPath')
    }
    $planJson = $display | ConvertTo-Json -Depth 8
    Write-Host $planJson
    if ($DryRun) { Write-Host '[DRY RUN] No workload was started and no log/report was written.'; return 0 }
    if (-not (Test-Path -LiteralPath $Plan.Executable -PathType Leaf)) { throw "Executable not found: $($Plan.Executable)" }
    if (-not (Test-Path -LiteralPath $Plan.WorkingDirectory -PathType Container)) { throw "Working directory not found: $($Plan.WorkingDirectory)" }
    $logPath = Get-GpuSetting $Plan 'LogPath'
    $reportPath = Get-GpuSetting $Plan 'ReportPath'
    foreach ($path in @($logPath, $reportPath)) {
        if (-not [string]::IsNullOrWhiteSpace([string]$path)) {
            $directory = Split-Path -Parent $path
            if (-not (Test-Path -LiteralPath $directory -PathType Container)) { [void](New-Item -ItemType Directory -Path $directory -Force) }
        }
    }
    $process = New-Object Diagnostics.Process
    $process.StartInfo = New-GpuProcessStartInfo $Plan.Executable ([string[]]$Plan.Arguments) $Plan.WorkingDirectory $Plan.Environment
    $writer = $null
    $started = $false
    try {
        if (-not [string]::IsNullOrWhiteSpace([string]$logPath)) {
            $writer = New-Object IO.StreamWriter($logPath, $false, (New-Object Text.UTF8Encoding($false)))
            $writer.AutoFlush = $true
            $writer.WriteLine($planJson)
        }
        $started = $process.Start()
        if (-not $started) { throw "Could not start: $($Plan.Executable)" }
        $outTask = $process.StandardOutput.ReadLineAsync()
        $errTask = $process.StandardError.ReadLineAsync()
        # Poll asynchronous reads on this runspace. Both pipes are drained while
        # the process runs; no PowerShell callback runs on a background thread.
        while ($null -ne $outTask -or $null -ne $errTask) {
            $progress = $false
            if ($null -ne $outTask -and $outTask.IsCompleted) {
                $line = $outTask.GetAwaiter().GetResult()
                if ($null -eq $line) { $outTask = $null }
                else {
                    Write-Host $line
                    if ($null -ne $writer) { $writer.WriteLine($line) }
                    $outTask = $process.StandardOutput.ReadLineAsync()
                }
                $progress = $true
            }
            if ($null -ne $errTask -and $errTask.IsCompleted) {
                $line = $errTask.GetAwaiter().GetResult()
                if ($null -eq $line) { $errTask = $null }
                else {
                    Write-Host $line
                    if ($null -ne $writer) { $writer.WriteLine('[stderr] ' + $line) }
                    $errTask = $process.StandardError.ReadLineAsync()
                }
                $progress = $true
            }
            if (-not $progress) { [Threading.Thread]::Sleep(20) }
        }
        $process.WaitForExit()
        $exitCode = $process.ExitCode
        if ($null -ne $writer) { $writer.WriteLine("[exit] $exitCode") }
        if ($exitCode -ne 0) { Write-Host "[FAILED] Child process exited with code $exitCode." }
        return $exitCode
    }
    finally {
        # Only our own unfinished child is stopped on cancellation/exception.
        # No existing process (including VRChat) is discovered or terminated.
        if ($started) {
            try { if (-not $process.HasExited) { $process.Kill(); $process.WaitForExit() } }
            catch { Write-Warning "Could not stop the child process: $($_.Exception.Message)" }
        }
        if ($null -ne $writer) { $writer.Dispose() }
        $process.Dispose()
    }
}

function Test-GpuWorkstation {
    [CmdletBinding()]
    param([Parameter(Mandatory = $true)][object]$Config, [Parameter(Mandatory = $true)][string]$RepositoryRoot)
    Assert-GpuWorkstationConfig $Config
    $base = Get-GpuConfigDirectory $Config $RepositoryRoot
    [pscustomobject]@{ Name = 'PowerShell'; Status = 'PASS'; Detail = $PSVersionTable.PSVersion.ToString() }
    $inventory = @()
    try {
        $smi = Resolve-GpuExecutable $Config.NvidiaSmiPath $base 'nvidia-smi'
        $inventory = @(Get-GpuInventory -NvidiaSmiPath $smi)
        foreach ($device in $inventory) {
            [pscustomobject]@{ Name = "GPU $($device.Index)"; Status = 'PASS'; Detail = "$($device.Name); $($device.Uuid); VRAM free/total $($device.MemoryFreeMiB)/$($device.MemoryTotalMiB) MiB; driver $($device.DriverVersion)" }
        }
    }
    catch { [pscustomobject]@{ Name = 'GPU discovery'; Status = 'FAIL'; Detail = $_.Exception.Message } }
    if ($inventory.Count -gt 0) {
        foreach ($profile in @('Single', 'Dual', 'VRChat')) {
            try {
                $selection = Resolve-GpuSelection -Config $Config -Profile $profile -Inventory $inventory
                [pscustomobject]@{ Name = "Profile $profile"; Status = 'PASS'; Detail = (@($selection.Gpus | ForEach-Object { $_.Uuid }) -join ', ') }
            }
            catch { [pscustomobject]@{ Name = "Profile $profile"; Status = 'WARN'; Detail = $_.Exception.Message } }
        }
    }
    foreach ($tool in @('cmake', 'ninja', 'cl')) {
        $command = Get-Command $tool -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        $status = 'PASS'; $detail = ''
        if ($null -eq $command) { $status = 'WARN'; $detail = 'Not on PATH. Build requires CMake, Ninja, and the Visual Studio C++ toolchain.' }
        else { $detail = $command.Source }
        [pscustomobject]@{ Name = $tool; Status = $status; Detail = $detail }
    }
    try {
        # Use the same discovery/version check as Build, in an isolated child.
        $helper = Join-Path $RepositoryRoot 'scripts/use-cuda135.ps1'
        if (-not (Test-Path -LiteralPath $helper -PathType Leaf)) { throw "CUDA toolkit helper not found: $helper" }
        $checkArguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $helper)
        if (-not [string]::IsNullOrWhiteSpace([string]$Config.Build.CudaRoot)) {
            $checkArguments += @('-CudaRoot', (Resolve-GpuPath $Config.Build.CudaRoot $base))
        }
        $check = Invoke-GpuCapturedProcess (Get-GpuPowerShellExecutable) $checkArguments $RepositoryRoot
        if ($check.ExitCode -ne 0) {
            throw 'CUDA Toolkit 13.5 was not detected. Set Build.CudaRoot or CUDA_PATH_V13_5; run scripts/use-cuda135.ps1 for details.'
        }
        [pscustomobject]@{ Name = 'CUDA compiler'; Status = 'PASS'; Detail = $check.StdOut.Trim() }
    }
    catch { [pscustomobject]@{ Name = 'CUDA compiler'; Status = 'WARN'; Detail = $_.Exception.Message } }
    try {
        $suite = Get-GpuSuiteExecutable $Config $RepositoryRoot
        [pscustomobject]@{ Name = 'Kernel suite'; Status = 'PASS'; Detail = $suite }
    }
    catch { [pscustomobject]@{ Name = 'Kernel suite'; Status = 'WARN'; Detail = $_.Exception.Message } }
    try {
        $server = Resolve-GpuExecutable $Config.Llama.ServerPath $base 'Llama.ServerPath'
        [pscustomobject]@{ Name = 'llama-server'; Status = 'PASS'; Detail = $server }
    }
    catch { [pscustomobject]@{ Name = 'llama-server'; Status = 'WARN'; Detail = $_.Exception.Message } }
    foreach ($modelEntry in @(
        @{ Name = 'Default model'; Path = $Config.Llama.ModelPath },
        @{ Name = 'VRChat model'; Path = $Config.Profiles.VRChat.ModelPath }
    )) {
        $status = 'WARN'; $detail = 'Not configured. Set an existing local GGUF; model downloads are not performed.'
        if (-not [string]::IsNullOrWhiteSpace([string]$modelEntry.Path)) {
            $detail = Resolve-GpuPath $modelEntry.Path $base
            if (Test-Path -LiteralPath $detail -PathType Leaf) { $status = 'PASS' }
            else { $detail = 'Not found: ' + $detail }
        }
        [pscustomobject]@{ Name = $modelEntry.Name; Status = $status; Detail = $detail }
    }
}

function Read-GpuPrompt {
    param([string]$Label, [string]$Default)
    $value = Read-Host "$Label [$Default]"
    if ([Console]::IsInputRedirected -and $null -eq $value) {
        throw 'No interactive input is available. Open Start-GpuWorkstation.cmd or run Configure in an interactive PowerShell terminal.'
    }
    if ([string]::IsNullOrWhiteSpace($value)) { return $Default }
    return Remove-GpuOuterQuotes $value
}

function Initialize-GpuWorkstationConfig {
    [CmdletBinding()]
    param([Parameter(Mandatory = $true)][string]$Path, [Parameter(Mandatory = $true)][string]$RepositoryRoot)
    $fullPath = Resolve-GpuPath $Path $RepositoryRoot
    if (Test-Path -LiteralPath $fullPath -PathType Leaf) { $config = Read-GpuWorkstationConfig $fullPath $RepositoryRoot }
    else { $config = Read-GpuWorkstationConfig (Join-Path $RepositoryRoot 'config/gpu-workstation.example.json') $RepositoryRoot }
    Write-Host 'Paths may be absolute or relative to the local configuration file. Press Enter to keep a value.'
    Write-Host 'Use full GPU UUIDs for stable selections. This setup does not install tools or download models.'
    try {
        $smi = Resolve-GpuExecutable $config.NvidiaSmiPath (Split-Path -Parent $fullPath) 'nvidia-smi'
        Write-Host ((Get-GpuInventory -NvidiaSmiPath $smi | Format-Table Index, Name, Uuid, MemoryTotalMiB -AutoSize | Out-String).TrimEnd())
    }
    catch { Write-Host "GPU discovery unavailable during setup: $($_.Exception.Message)" }
    foreach ($profileName in @('Single', 'Dual', 'VRChat')) {
        $profile = Get-GpuSetting $config.Profiles $profileName
        $value = Read-GpuPrompt "$profileName GPU selector(s), comma separated" ($profile.Gpus -join ',')
        $profile.Gpus = @($value -split ',' | ForEach-Object { $_.Trim() })
    }
    $value = Read-GpuPrompt 'GPU reserved for VRChat rendering' ($config.Profiles.VRChat.ReservedGpus -join ',')
    $config.Profiles.VRChat.ReservedGpus = @($value -split ',' | ForEach-Object { $_.Trim() })
    $config.Llama.ServerPath = Read-GpuPrompt 'Existing CUDA llama-server.exe path' $config.Llama.ServerPath
    $config.Llama.ModelPath = Read-GpuPrompt 'Existing default GGUF model path' $config.Llama.ModelPath
    $config.Profiles.VRChat.ModelPath = Read-GpuPrompt 'Separate GGUF path for VRChat profile (must fit its LLM GPU)' $config.Profiles.VRChat.ModelPath
    $config.Build.CudaRoot = Read-GpuPrompt 'CUDA toolkit root (empty means auto-detect)' $config.Build.CudaRoot
    $jobs = Read-GpuPrompt 'Parallel build jobs' ([string]$config.Build.Jobs)
    Assert-GpuInteger $jobs 'Build.Jobs' 1 1024
    $config.Build.Jobs = [int]$jobs
    Assert-GpuWorkstationConfig $config
    $directory = Split-Path -Parent $fullPath
    if (-not (Test-Path -LiteralPath $directory -PathType Container)) { [void](New-Item -ItemType Directory -Path $directory -Force) }
    $serializable = $config | Select-Object -Property * -ExcludeProperty _ConfigDirectory, _ConfigPath
    $json = $serializable | ConvertTo-Json -Depth 10
    $temporaryPath = $fullPath + '.tmp-' + [guid]::NewGuid().ToString('N')
    try {
        [IO.File]::WriteAllText($temporaryPath, $json + [Environment]::NewLine, (New-Object Text.UTF8Encoding($false)))
        Move-Item -LiteralPath $temporaryPath -Destination $fullPath -Force
    }
    finally { if (Test-Path -LiteralPath $temporaryPath) { Remove-Item -LiteralPath $temporaryPath -Force } }
    Write-Host "Saved configuration: $fullPath"
    return Read-GpuWorkstationConfig $fullPath $RepositoryRoot
}

Export-ModuleMember -Function Read-GpuWorkstationConfig, Get-GpuInventory, Resolve-GpuSelection, New-GpuWorkstationPlan, Invoke-GpuWorkstationPlan, Test-GpuWorkstation, Initialize-GpuWorkstationConfig
