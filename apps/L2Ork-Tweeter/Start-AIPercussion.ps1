param(
    [string]$FeedbackDir = (Join-Path $env:LOCALAPPDATA 'TweeterAIPercussionV5\feedback'),
    [string]$DpoRoot = '',
    [string]$PdExecutable = '',
    [int]$Port = 19785,
    [switch]$Cpu,
    [switch]$BridgeOnly,
    [switch]$Stop
)

$ErrorActionPreference = 'Stop'
$tweeterRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repositoryRoot = (Resolve-Path (Join-Path $tweeterRoot '..\..')).Path
$modelRoot = Join-Path $repositoryRoot 'apps\smollm135\V5-variedOrder'
$outputRoot = Join-Path $modelRoot 'output_countdown_v1'
if (-not $DpoRoot) { $DpoRoot = Join-Path $outputRoot 'DPOPreferenceRuns' }
$FeedbackDir = [IO.Path]::GetFullPath($FeedbackDir)
$DpoRoot = [IO.Path]::GetFullPath($DpoRoot)
New-Item -ItemType Directory -Force -Path $FeedbackDir | Out-Null
New-Item -ItemType Directory -Force -Path $DpoRoot | Out-Null
$python = (Get-Command python -ErrorAction Stop).Source
$stdout = Join-Path $FeedbackDir 'bridge.stdout.log'
$stderr = Join-Path $FeedbackDir 'bridge.stderr.log'
$identityText = $FeedbackDir.ToLowerInvariant() + '|' + $DpoRoot.ToLowerInvariant()
$identityBytes = [Text.Encoding]::UTF8.GetBytes($identityText)
$sha = [Security.Cryptography.SHA256]::Create()
try {
    $identity = ([BitConverter]::ToString($sha.ComputeHash($identityBytes)) -replace '-', '').ToLowerInvariant()
    $legacyFeedback = [IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA 'TweeterAIPercussion\feedback'))
    $legacyDpo = [IO.Path]::GetFullPath((Join-Path $repositoryRoot 'apps\smollm135\MostRecentOutput\DPOPreferenceRuns'))
    $legacyText = $legacyFeedback.ToLowerInvariant() + '|' + $legacyDpo.ToLowerInvariant()
    $legacyIdentity = ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($legacyText))) -replace '-', '').ToLowerInvariant()
}
finally { $sha.Dispose() }

function Test-AIBridge {
    param([string]$ExpectedIdentity)
    $client = [Net.Sockets.TcpClient]::new()
    try {
        $client.Connect('127.0.0.1', $Port)
        $client.ReceiveTimeout = 2000
        $reader = [IO.StreamReader]::new($client.GetStream())
        for ($i = 0; $i -lt 3; $i++) {
            $line = $reader.ReadLine()
            if ($line -match '^ai_bridge ([0-9a-f]{64});$') {
                return ($Matches[1] -eq $ExpectedIdentity)
            }
        }
        return $false
    } finally {
        $client.Dispose()
    }
}

$running = $false
$legacyRunning = $false
try {
    $running = Test-AIBridge -ExpectedIdentity $identity
    if (-not $running) { $legacyRunning = Test-AIBridge -ExpectedIdentity $legacyIdentity }
    if (-not $running -and -not $legacyRunning) { throw "Port $Port is occupied by a different AI bridge or service." }
} catch [Net.Sockets.SocketException] { }

if ($Stop) {
    if (-not $running -and -not $legacyRunning) { Write-Host 'AI bridge is not running.'; return }
    $client = [Net.Sockets.TcpClient]::new('127.0.0.1', $Port)
    try {
        $bytes = [Text.Encoding]::UTF8.GetBytes("shutdown;`n")
        $client.GetStream().Write($bytes, 0, $bytes.Length)
    } finally { $client.Dispose() }
    Write-Host 'AI bridge shutdown requested.'
    return
}

if ($legacyRunning) { throw "The V4EA bridge is running on port $Port. Run this script with -Stop, then start it again to load V5." }

if (-not $running) {
    $arguments = @('-m', 'percussion_generation_v4ea',
                   '--output-dir', ('"' + $outputRoot + '"'), 'plugin-serve',
                   '--feedback-dir', ('"' + $FeedbackDir + '"'),
                   '--dpo-root', ('"' + $DpoRoot + '"'), '--port', "$Port")
    if ($Cpu) { $arguments += '--cpu' }
    $process = Start-Process -FilePath $python -ArgumentList $arguments `
        -WorkingDirectory $modelRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $deadline = [DateTime]::UtcNow.AddSeconds(120)
    while ([DateTime]::UtcNow -lt $deadline) {
        if ($process.HasExited) { throw "AI bridge exited with code $($process.ExitCode). See $stderr" }
        try {
            $running = Test-AIBridge -ExpectedIdentity $identity
            if (-not $running) { throw "Port $Port is occupied by a different AI bridge or service." }
            break
        } catch [Net.Sockets.SocketException] { Start-Sleep -Milliseconds 500 }
    }
    if (-not $running) { throw "AI bridge did not become ready. See $stderr" }
    Write-Host "AI bridge started (PID $($process.Id))."
} else {
    Write-Host "AI bridge is already listening on 127.0.0.1:$Port."
}

if ($BridgeOnly) { return }
$patch = Join-Path $tweeterRoot 'L2Ork-Tweeter.pd'
if (-not $PdExecutable) {
    $found = Get-Command pd-l2ork,pd -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) { $PdExecutable = $found.Source }
    if (-not $PdExecutable) {
        $installed = 'C:\Program Files (x86)\Pd-L2Ork\bin\pd-l2ork.exe'
        if (Test-Path -LiteralPath $installed) { $PdExecutable = $installed }
    }
}
if ($PdExecutable) {
    Start-Process -FilePath $PdExecutable -ArgumentList @('"' + $patch + '"') `
        -WorkingDirectory $tweeterRoot -WindowStyle Normal | Out-Null
    Write-Host 'Opened the Tweeter patch. Use RANDOM SESSION while disconnected from multiplayer.'
} else {
    Write-Host "Open this patch in PD-L2Ork: $patch"
}
Write-Host "Feedback directory: $FeedbackDir"
Write-Host "Bridge logs: $stdout and $stderr"
