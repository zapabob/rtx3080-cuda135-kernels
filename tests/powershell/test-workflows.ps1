<#
Run with Windows PowerShell 5.1 or PowerShell 7. No GPU, CUDA, model download,
Pester, or administrator access is needed. Native execution tests launch only
a short-lived PowerShell fixture, never a real model or benchmark.
#>
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script:Assertions = 0
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$temporaryRoot = Join-Path ([IO.Path]::GetTempPath()) ('gpu workflow tests ' + [guid]::NewGuid().ToString('N'))
$engineName = 'pwsh'
if ($env:OS -eq 'Windows_NT') {
    $engineName = 'pwsh.exe'
    if ($PSVersionTable.PSEdition -eq 'Desktop') { $engineName = 'powershell.exe' }
}
$engine = Join-Path $PSHOME $engineName
$savedEnvironment = @{}
foreach ($name in @('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'LLAMA_ARG_MODEL_URL', 'LLAMA_ARG_HOST')) {
    $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}

function Assert-True {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw "Assertion failed: $Message" }
    $script:Assertions++
}

function Assert-Equal {
    param([object]$Actual, [object]$Expected, [string]$Message)
    Assert-True ($Actual -ceq $Expected) "$Message; expected <$Expected>, got <$Actual>"
}

function Assert-StringArray {
    param([AllowEmptyCollection()][object[]]$Actual, [AllowEmptyCollection()][object[]]$Expected, [string]$Message)
    Assert-Equal $Actual.Count $Expected.Count "$Message (count)"
    for ($i = 0; $i -lt $Expected.Count; $i++) {
        Assert-Equal ([string]$Actual[$i]) ([string]$Expected[$i]) "$Message (element $i)"
    }
}

function Assert-Throws {
    param([scriptblock]$Body, [string]$Pattern, [string]$Message)
    $caught = $false
    try { & $Body | Out-Null }
    catch {
        $caught = $true
        Assert-True ($_.Exception.Message -match $Pattern) "$Message (unexpected error: $($_.Exception.Message))"
    }
    Assert-True $caught "$Message (did not throw)"
}

function Get-ArgumentValue {
    param([string[]]$Arguments, [string]$Name)
    $index = [Array]::IndexOf($Arguments, $Name)
    if ($index -lt 0 -or $index + 1 -ge $Arguments.Count) { throw "Missing argument $Name" }
    return $Arguments[$index + 1]
}

function Read-TestConfig {
    return Read-GpuWorkstationConfig -Path $script:ConfigPath -RepositoryRoot $root
}

function Invoke-LauncherWithoutInput {
    param([string]$ScriptPath, [string[]]$Arguments = @())
    $module = Get-Module GpuWorkstation
    $process = New-Object Diagnostics.Process
    $process.StartInfo = & $module {
        param($EnginePath, $EntryPath, $Directory, $ExtraArguments)
        New-GpuProcessStartInfo $EnginePath (@('-NoLogo', '-NoProfile', '-File', $EntryPath) + $ExtraArguments) $Directory
    } $engine $ScriptPath $temporaryRoot $Arguments
    $process.StartInfo.RedirectStandardInput = $true
    try {
        [void]$process.Start()
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        $process.StandardInput.Close()
        if (-not $process.WaitForExit(10000)) {
            $process.Kill()
            $process.WaitForExit()
            throw 'Launcher did not terminate after stdin reached EOF.'
        }
        return [pscustomobject]@{
            ExitCode = $process.ExitCode
            Output = $stdout.GetAwaiter().GetResult() + $stderr.GetAwaiter().GetResult()
        }
    }
    finally { $process.Dispose() }
}

try {
    [void](New-Item -ItemType Directory -Path $temporaryRoot)
    foreach ($path in @(Get-ChildItem -LiteralPath $root -Recurse -File | Where-Object { $_.Extension -in @('.ps1', '.psm1') })) {
        $tokens = $null
        $errors = $null
        [void][Management.Automation.Language.Parser]::ParseFile($path.FullName, [ref]$tokens, [ref]$errors)
        Assert-Equal @($errors).Count 0 "PowerShell parser: $($path.Name)"
    }
    Import-Module (Join-Path $root 'scripts/GpuWorkstation.psm1') -Force

    $configDirectory = Join-Path $temporaryRoot 'local settings'
    $buildDirectory = Join-Path $configDirectory 'suite output'
    $modelDirectory = Join-Path $configDirectory 'models with spaces'
    [void](New-Item -ItemType Directory -Path $configDirectory, $buildDirectory, $modelDirectory -Force)
    $modelPath = Join-Path $modelDirectory 'local & model.gguf'
    $smallModelPath = Join-Path $modelDirectory 'smaller model.gguf'
    [IO.File]::WriteAllText($modelPath, 'fixture only - not a real GGUF')
    [IO.File]::WriteAllText($smallModelPath, 'fixture only - not a real GGUF')
    [IO.File]::WriteAllText((Join-Path $buildDirectory 'rtx3080_kernel_suite.exe'), 'fixture only - never executed')
    $example = Get-Content -LiteralPath (Join-Path $root 'config/gpu-workstation.example.json') -Raw | ConvertFrom-Json
    $example.Build.Directory = 'suite output'
    $example.Llama.ServerPath = $engine
    $example.Llama.ModelPath = 'models with spaces/local & model.gguf'
    $script:ConfigPath = Join-Path $configDirectory 'workstation.json'
    [IO.File]::WriteAllText($script:ConfigPath, ($example | ConvertTo-Json -Depth 10))
    $config = Read-TestConfig
    Assert-Equal $config._ConfigDirectory $configDirectory 'Relative settings use the config directory'
    Assert-Equal $config.Build.Jobs 4 'Default build concurrency'

    $gpu5060 = [pscustomobject]@{
        Index = 1; Uuid = 'GPU-11111111-1111-1111-1111-111111111111'; Name = 'NVIDIA GeForce RTX 5060 Ti'
        MemoryTotalMiB = 16384; MemoryFreeMiB = 15000; DriverVersion = 'fixture'
    }
    $gpu3080 = [pscustomobject]@{
        Index = 0; Uuid = 'GPU-22222222-2222-2222-2222-222222222222'; Name = 'NVIDIA GeForce RTX 3080'
        MemoryTotalMiB = 10240; MemoryFreeMiB = 9000; DriverVersion = 'fixture'
    }
    $inventory = @($gpu3080, $gpu5060)
    $selected = Resolve-GpuSelection -Config $config -Profile Single -Inventory $inventory
    Assert-Equal $selected.Gpus[0].Uuid $gpu5060.Uuid 'Single selects by model name, not ordinal zero'
    $selected = Resolve-GpuSelection -Config $config -Profile Dual -Inventory $inventory
    Assert-StringArray @($selected.Gpus.Uuid) @($gpu5060.Uuid, $gpu3080.Uuid) 'Dual preserves configured order'
    $selected = Resolve-GpuSelection -Config $config -Profile Single -Inventory $inventory -Gpu '0'
    Assert-Equal $selected.Gpus[0].Uuid $gpu3080.Uuid 'Explicit inventory index resolves to UUID'
    $selected = Resolve-GpuSelection -Config $config -Profile Single -Inventory @($gpu5060, $gpu3080) -Gpu $gpu3080.Uuid
    Assert-Equal $selected.Gpus[0].Uuid $gpu3080.Uuid 'UUID is stable under inventory reorder'
    Assert-Throws { Resolve-GpuSelection -Config $config -Inventory @() } 'No GPUs' 'Empty inventory fails'
    Assert-Throws { Resolve-GpuSelection -Config $config -Inventory $inventory -Gpu 'RTX 9999' } 'did not match' 'Missing GPU fails'
    Assert-Throws { Resolve-GpuSelection -Config $config -Inventory $inventory -Gpu 'NVIDIA' } 'ambiguous' 'Ambiguous GPU fails'
    Assert-Throws { Resolve-GpuSelection -Config $config -Profile Dual -Inventory $inventory -Gpu @($gpu3080.Uuid, 'RTX 3080') } 'twice' 'Duplicate physical GPU fails'
    Assert-Throws { Resolve-GpuSelection -Config $config -Profile Dual -Inventory $inventory -Gpu 'RTX 3080' } 'requires 2' 'Dual requires two GPUs'
    Assert-Throws { Resolve-GpuSelection -Config $config -Profile VRChat -Inventory $inventory -Gpu 'RTX 5060 Ti' } 'reserved' 'VRChat rendering GPU cannot run its LLM'
    $selected = Resolve-GpuSelection -Config $config -Profile VRChat -Inventory $inventory
    Assert-Equal $selected.Gpus[0].Uuid $gpu3080.Uuid 'VRChat LLM selects 3080'
    Assert-Equal $selected.ReservedGpus[0].Uuid $gpu5060.Uuid 'VRChat reserves 5060 Ti'

    $buildPlan = New-GpuWorkstationPlan -Action Build -Config $config -RepositoryRoot $root -Inventory @()
    Assert-True ($buildPlan.Arguments -contains '-SkipRun') 'Build does not accidentally execute an unselected GPU'
    Assert-Equal (Get-ArgumentValue $buildPlan.Arguments '-BuildDir') $buildDirectory 'Build path is relative to config'
    Assert-Equal (Get-ArgumentValue $buildPlan.Arguments '-Jobs') '4' 'Build passes configured concurrency'
    Assert-True ($buildPlan.Arguments -notcontains '-CudaRoot') 'Empty toolkit root uses auto-detection'
    $config.Build.StrictSm86Only = $true
    $buildPlan = New-GpuWorkstationPlan -Action Build -Config $config -RepositoryRoot $root
    Assert-True ($buildPlan.Arguments -contains '-StrictSm86Only') 'Strict architecture flag reaches build script'
    $config = Read-TestConfig
    $verify = New-GpuWorkstationPlan -Action Verify -Config $config -RepositoryRoot $root -Gpu 'RTX 3080' -Inventory $inventory
    Assert-Equal $verify.Environment.CUDA_VISIBLE_DEVICES $gpu3080.Uuid 'Verify isolates selected UUID'
    Assert-Equal (Get-ArgumentValue $verify.Arguments '--device') '0' 'Suite uses child-local CUDA ordinal'
    Assert-True ($verify.Arguments -contains '--verify-only') 'Verify requests correctness checks'
    Assert-Equal (Get-ArgumentValue $verify.Arguments '--report') $verify.ReportPath 'Verify passes its report path'
    Assert-True (-not (Test-Path -LiteralPath $verify.ReportPath)) 'Planning does not write a report'
    $benchmarks = @(New-GpuWorkstationPlan -Action Benchmark -Profile Dual -Config $config -RepositoryRoot $root -Inventory $inventory)
    Assert-Equal $benchmarks.Count 2 'Dual benchmark creates two separate GPU jobs'
    Assert-StringArray @($benchmarks | ForEach-Object { $_.Environment.CUDA_VISIBLE_DEVICES }) @($gpu5060.Uuid, $gpu3080.Uuid) 'Each benchmark isolates one GPU'
    Assert-True ($benchmarks[0].Arguments -notcontains '--verify-only') 'Benchmark includes timing work'
    Assert-True ($benchmarks[0].ReportPath -ne $benchmarks[1].ReportPath) 'Dual reports do not collide'

    $env:LLAMA_ARG_MODEL_URL = 'https://example.invalid/never-download.gguf'
    $env:LLAMA_ARG_HOST = '0.0.0.0'
    $single = New-GpuWorkstationPlan -Action Llm -Config $config -RepositoryRoot $root -Inventory $inventory
    Assert-Equal (Get-ArgumentValue $single.Arguments '--model') $modelPath 'LLM model path preserves spaces and metacharacters'
    Assert-Equal (Get-ArgumentValue $single.Arguments '--ctx-size') '4096' 'Single context default'
    Assert-Equal (Get-ArgumentValue $single.Arguments '--device') 'CUDA0' 'Explicit CUDA backend device'
    Assert-Equal (Get-ArgumentValue $single.Arguments '--split-mode') 'none' 'Single does not split model'
    Assert-Equal (Get-ArgumentValue $single.Arguments '--host') '127.0.0.1' 'Server binds to loopback'
    Assert-True ($null -eq $single.Environment.LLAMA_ARG_MODEL_URL) 'Inherited remote-model option is removed in child'
    Assert-True ($null -eq $single.Environment.LLAMA_ARG_HOST) 'Inherited bind address is removed in child'
    Assert-Equal $single.Environment.LLAMA_ARG_OFFLINE '1' 'Server is configured for local assets'
    Assert-Equal $env:LLAMA_ARG_HOST '0.0.0.0' 'Planning does not change parent environment'
    foreach ($quote in @("'", '"')) {
        $quotedConfig = Read-TestConfig
        $quotedConfig.Llama.ServerPath = $quote + $engine + $quote
        $quotedConfig.Llama.ModelPath = $quote + $modelPath + $quote
        $quoted = New-GpuWorkstationPlan -Action Llm -Config $quotedConfig -RepositoryRoot $root -Inventory $inventory
        Assert-Equal $quoted.Executable $engine 'Previously saved quoted executable paths resolve correctly'
        Assert-Equal (Get-ArgumentValue $quoted.Arguments '--model') $modelPath 'Previously saved quoted model paths resolve correctly'
    }
    $config.Llama.ContextSize = 8192
    $changedContext = New-GpuWorkstationPlan -Action Llm -Config $config -RepositoryRoot $root -Inventory $inventory
    Assert-Equal (Get-ArgumentValue $changedContext.Arguments '--ctx-size') '8192' 'Global context changes reach profiles without an override'
    $changedContext = New-GpuWorkstationPlan -Action Llm -Profile VRChat -Config $config -RepositoryRoot $root -Inventory $inventory -ModelPath $smallModelPath
    Assert-Equal (Get-ArgumentValue $changedContext.Arguments '--ctx-size') '2048' 'VRChat context override survives global changes'
    $config = Read-TestConfig
    $dual = New-GpuWorkstationPlan -Action Llm -Profile Dual -Config $config -RepositoryRoot $root -Inventory $inventory
    Assert-Equal $dual.Environment.CUDA_VISIBLE_DEVICES ($gpu5060.Uuid + ',' + $gpu3080.Uuid) 'Dual CUDA visibility order'
    Assert-Equal (Get-ArgumentValue $dual.Arguments '--device') 'CUDA0,CUDA1' 'Dual explicitly selects CUDA devices'
    Assert-Equal (Get-ArgumentValue $dual.Arguments '--split-mode') 'layer' 'Dual uses layer splitting'
    Assert-True ($dual.Arguments -notcontains '--tensor-split') 'Default split uses runtime memory estimates'
    $config.Profiles.Dual.TensorSplit = @(16, 10)
    $dual = New-GpuWorkstationPlan -Action Llm -Profile Dual -Config $config -RepositoryRoot $root -Inventory $inventory
    Assert-Equal (Get-ArgumentValue $dual.Arguments '--tensor-split') '16,10' 'Explicit tensor split is passed without changing GPU order'
    $config = Read-TestConfig
    Assert-Throws { New-GpuWorkstationPlan -Action Llm -Profile VRChat -Config $config -RepositoryRoot $root -Inventory $inventory } 'VRChat.ModelPath' 'VRChat requires an explicitly chosen model'
    $vrchat = New-GpuWorkstationPlan -Action Llm -Profile VRChat -Config $config -RepositoryRoot $root -Inventory $inventory -ModelPath $smallModelPath
    Assert-Equal $vrchat.Environment.CUDA_VISIBLE_DEVICES $gpu3080.Uuid 'VRChat keeps rendering GPU out of LLM CUDA visibility'
    Assert-Equal (Get-ArgumentValue $vrchat.Arguments '--ctx-size') '2048' 'VRChat context default'
    Assert-Equal (Get-ArgumentValue $vrchat.Arguments '--model') $smallModelPath 'Explicit smaller model override'
    $config.Build.Jobs = 0
    Assert-Throws { New-GpuWorkstationPlan -Action Build -Config $config -RepositoryRoot $root } 'Build.Jobs' 'Invalid concurrency fails before execution'
    $config = Read-TestConfig
    $config.Llama.Host = '0.0.0.0'
    Assert-Throws { New-GpuWorkstationPlan -Action Llm -Config $config -RepositoryRoot $root -Inventory $inventory } 'loopback' 'Invalid bind address fails before execution'
    $config = Read-TestConfig
    $config.Profiles.Dual.TensorSplit = @(1, -1)
    Assert-Throws { New-GpuWorkstationPlan -Action Llm -Profile Dual -Config $config -RepositoryRoot $root -Inventory $inventory } 'positive' 'Invalid split weights fail'

    $fixturePath = Join-Path $temporaryRoot 'native child fixture.ps1'
    $fixtureSource = @'
param([string]$ResultPath, [int]$ExitCode)
$result = [ordered]@{
    Arguments = @($args)
    VisibleDevices = $env:CUDA_VISIBLE_DEVICES
    DeviceOrder = $env:CUDA_DEVICE_ORDER
    RemovedSetting = [Environment]::GetEnvironmentVariable('LLAMA_ARG_MODEL_URL', 'Process')
}
[IO.File]::WriteAllText($ResultPath, ($result | ConvertTo-Json -Depth 5))
[Console]::Out.WriteLine('fixture stdout')
[Console]::Error.WriteLine('fixture stderr')
[Console]::Out.Write('unterminated final line')
exit $ExitCode
'@
    [IO.File]::WriteAllText($fixturePath, $fixtureSource)
    $childResult = Join-Path $temporaryRoot 'child result.json'
    $fixtureArguments = @('path with spaces', 'literal & ; $() text', 'embedded "quote"', 'trailing slash \', '')
    $processPlan = [pscustomobject]@{
        Executable = $engine
        Arguments = @('-NoLogo', '-NoProfile', '-NonInteractive', '-File', $fixturePath, $childResult, '0') + $fixtureArguments
        Environment = @{ CUDA_VISIBLE_DEVICES = $gpu3080.Uuid; CUDA_DEVICE_ORDER = 'PCI_BUS_ID'; LLAMA_ARG_MODEL_URL = $null }
        WorkingDirectory = $temporaryRoot
        LogPath = (Join-Path $temporaryRoot 'execution logs/child.log')
        ReportPath = (Join-Path $temporaryRoot 'execution reports/unused.json')
    }
    $env:CUDA_VISIBLE_DEVICES = 'parent visibility sentinel'
    $env:CUDA_DEVICE_ORDER = 'parent order sentinel'
    $code = Invoke-GpuWorkstationPlan -Plan $processPlan -DryRun 6>$null
    Assert-Equal $code 0 'DryRun returns success'
    Assert-True (-not (Test-Path -LiteralPath $childResult)) 'DryRun does not start child'
    Assert-True (-not (Test-Path -LiteralPath (Split-Path -Parent $processPlan.LogPath))) 'DryRun does not create log directory'
    Assert-True (-not (Test-Path -LiteralPath (Split-Path -Parent $processPlan.ReportPath))) 'DryRun does not create report directory'
    $code = Invoke-GpuWorkstationPlan -Plan $processPlan 6>$null
    Assert-Equal $code 0 'Successful native child returns zero'
    $child = Get-Content -LiteralPath $childResult -Raw | ConvertFrom-Json
    Assert-StringArray @($child.Arguments) $fixtureArguments 'Native argv boundaries survive without shell interpretation'
    Assert-Equal $child.VisibleDevices $gpu3080.Uuid 'Child receives selected CUDA UUID'
    Assert-Equal $child.DeviceOrder 'PCI_BUS_ID' 'Child receives CUDA ordering'
    Assert-True ([string]::IsNullOrEmpty($child.RemovedSetting)) 'Child removes inherited option'
    Assert-Equal $env:CUDA_VISIBLE_DEVICES 'parent visibility sentinel' 'Native success preserves parent CUDA visibility'
    Assert-Equal $env:CUDA_DEVICE_ORDER 'parent order sentinel' 'Native success preserves parent CUDA order'
    Assert-Equal $env:LLAMA_ARG_MODEL_URL 'https://example.invalid/never-download.gguf' 'Native success preserves parent model setting'
    $log = Get-Content -LiteralPath $processPlan.LogPath -Raw
    Assert-True ($log -match 'fixture stdout') 'Native stdout is logged'
    Assert-True ($log -match '\[stderr\] fixture stderr') 'Native stderr is logged without failing a successful process'
    Assert-True ($log -match 'unterminated final line') 'Last output without newline is drained'
    Assert-True ($log -match '\[exit\] 0') 'Native success is recorded'
    $processPlan.Arguments[6] = '17'
    $code = Invoke-GpuWorkstationPlan -Plan $processPlan 6>$null
    Assert-Equal $code 17 'Nonzero native child exit is propagated'
    Assert-Equal $env:CUDA_VISIBLE_DEVICES 'parent visibility sentinel' 'Native failure preserves parent CUDA visibility'
    $log = Get-Content -LiteralPath $processPlan.LogPath -Raw
    Assert-True ($log -match '\[exit\] 17') 'Native failure is recorded'

    # Exercise the build script's real native-command wrapper without requiring
    # CUDA/MSVC. Load only its function definition; do not run the build body.
    # Windows PowerShell 5.1 represents native stderr differently from PS7.
    $buildTokens = $null
    $buildErrors = $null
    $buildAst = [Management.Automation.Language.Parser]::ParseFile((Join-Path $root 'scripts/build-and-verify.ps1'), [ref]$buildTokens, [ref]$buildErrors)
    $nativeWrapper = $buildAst.Find({ param($node)
        $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Invoke-CheckedNative'
    }, $true)
    Assert-True ($null -ne $nativeWrapper) 'Build has a checked native invocation function'
    . ([scriptblock]::Create($nativeWrapper.Extent.Text))
    $processPlan.Arguments[6] = '0'
    $buildOutput = @(Invoke-CheckedNative -FilePath $engine -Arguments $processPlan.Arguments -Description 'Successful fixture')
    Assert-True (($buildOutput -join [Environment]::NewLine) -match 'fixture stderr') 'Build permits stderr from a successful native command'
    Assert-Equal $ErrorActionPreference 'Stop' 'Build wrapper preserves caller error preference'
    $processPlan.Arguments[6] = '17'
    Assert-Throws { Invoke-CheckedNative -FilePath $engine -Arguments $processPlan.Arguments -Description 'Failing fixture' } 'exit code 17' 'Build rejects a failed native command'

    $launcher = Join-Path $root 'Start-GpuWorkstation.ps1'
    $missingConfig = Join-Path $temporaryRoot 'missing explicit configuration.json'
    $PSNativeCommandUseErrorActionPreference = $false
    $output = & $engine -NoLogo -NoProfile -NonInteractive -File $launcher -Action Build -ConfigPath $missingConfig -DryRun 2>&1
    Assert-True ($LASTEXITCODE -ne 0) 'Explicit missing configuration fails instead of using defaults'
    Assert-True (($output -join [Environment]::NewLine) -match 'Configuration not found') 'Missing configuration gives actionable error'
    $output = & $engine -NoLogo -NoProfile -NonInteractive -File $launcher -Action Build -ConfigPath $script:ConfigPath -DryRun 2>&1
    Assert-Equal $LASTEXITCODE 0 'Entrypoint Build DryRun works without CUDA or GPU discovery'
    Assert-True (($output -join [Environment]::NewLine) -match 'DRY RUN') 'Entrypoint forwards DryRun'
    $output = & $engine -NoLogo -NoProfile -NonInteractive -File $launcher -Action Configure -ConfigPath $missingConfig -DryRun 2>&1
    Assert-Equal $LASTEXITCODE 0 'Configure DryRun does not prompt'
    Assert-True (-not (Test-Path -LiteralPath $missingConfig)) 'Configure DryRun does not create configuration'

    $noInput = Invoke-LauncherWithoutInput -ScriptPath $launcher
    Assert-True ($noInput.ExitCode -ne 0) 'Menu with stdin EOF fails instead of spinning'
    Assert-True ($noInput.Output -match 'No interactive input') 'Menu EOF gives an actionable message'
    $noInput = Invoke-LauncherWithoutInput -ScriptPath $launcher -Arguments @('-Action', 'Configure', '-ConfigPath', $missingConfig)
    Assert-True ($noInput.ExitCode -ne 0) 'Configure with stdin EOF fails instead of saving defaults silently'
    Assert-True (-not (Test-Path -LiteralPath $missingConfig)) 'Configure EOF leaves settings untouched'

    $incompleteDirectory = Join-Path $temporaryRoot 'incomplete extracted folder'
    [void](New-Item -ItemType Directory -Path $incompleteDirectory)
    $incompleteLauncher = Join-Path $incompleteDirectory 'Start-GpuWorkstation.ps1'
    Copy-Item -LiteralPath $launcher -Destination $incompleteLauncher
    $output = & $engine -NoLogo -NoProfile -NonInteractive -File $incompleteLauncher -Action Build -DryRun 2>&1
    Assert-True ($LASTEXITCODE -ne 0) 'Partial extraction fails before running work'
    Assert-True (($output -join [Environment]::NewLine) -match 'Extract the entire ZIP') 'Partial extraction error explains the remedy'
    Assert-True (($output -join [Environment]::NewLine) -match 'PowerShell:') 'Startup errors include the PowerShell version'

    Write-Host "PASS: $script:Assertions PowerShell assertions on $($PSVersionTable.PSVersion); no GPU workload executed."
}
finally {
    foreach ($name in $savedEnvironment.Keys) { [Environment]::SetEnvironmentVariable($name, $savedEnvironment[$name], 'Process') }
    if (Test-Path -LiteralPath $temporaryRoot) { Remove-Item -LiteralPath $temporaryRoot -Recurse -Force }
}
