# Public portable edition. Preview by default, close only on explicit request.
[CmdletBinding(SupportsShouldProcess=$true)]
param([switch]$Apply, [switch]$CleanOnly)
$ErrorActionPreference = 'Stop'
$session = (Get-Process -Id $PID).SessionId
$owner = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$apps = @{
    'vivaldi.exe' = "$env:LOCALAPPDATA\Vivaldi\Application\vivaldi.exe"
    'Telegram.exe' = "$env:APPDATA\Telegram Desktop\Telegram.exe"
    'Spotify.exe' = "$env:APPDATA\Spotify\Spotify.exe"
    'Discord.exe' = "$env:LOCALAPPDATA\Discord\app-*\Discord.exe"
    'YandexTelemost.exe' = "$env:ProgramFiles\Yandex\YandexTelemost\YandexTelemost.exe"
    'ShareX.exe' = "$env:ProgramFiles\ShareX\ShareX.exe"
    'NVIDIA Overlay.exe' = "$env:ProgramFiles\NVIDIA Corporation\NVIDIA App\CEF\NVIDIA Overlay.exe"
    'NVIDIA App.exe' = "$env:ProgramFiles\NVIDIA Corporation\NVIDIA App\CEF\NVIDIA App.exe"
    'chrome.exe' = "$env:ProgramFiles\Google\Chrome\Application\chrome.exe"
    'msedge.exe' = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe"
    'firefox.exe' = "$env:ProgramFiles\Mozilla Firefox\firefox.exe"
}
function Candidates {
    $tasks = @(Get-CimInstance Win32_Process -Filter "SessionId=$session")
    $protected = @{}
    foreach ($t in $tasks) {
        if ($t.Name -in 'bb.exe','Throne.exe','ThroneCore.exe','bxd-muse.exe','bxd.exe','caddy.exe' -or
            $t.CommandLine -match 'remote-debugging|--headless|--enable-automation|--app-id=') {
            $protected[$t.ProcessId] = $true
        }
    }
    do {
        $n = $protected.Count
        foreach ($t in $tasks) {
            if ($protected.ContainsKey($t.ParentProcessId)) { $protected[$t.ProcessId] = $true }
        }
    } until ($n -eq $protected.Count)
    foreach ($t in $tasks) {
        if (!$apps.ContainsKey($t.Name) -or $protected.ContainsKey($t.ProcessId) -or $t.ExecutablePath -notlike $apps[$t.Name]) { continue }
        if ($t.Name -eq 'ShareX.exe' -and ($tasks | Where-Object { $_.ParentProcessId -eq $t.ProcessId -and $_.Name -eq 'ffmpeg.exe' })) { continue }
        if ((Invoke-CimMethod -InputObject $t -MethodName GetOwnerSid -ErrorAction SilentlyContinue).Sid -eq $owner) { $t }
    }
}
function Memory([string]$when) {
    $ram = [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    $gpu = 'unknown'
    if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) {
        $gpu = & nvidia-smi.exe -i 0 --query-gpu=memory.free --format=csv,noheader,nounits
    }
    Write-Host "$when available: RAM $ram MiB, VRAM $gpu MiB"
}
Memory 'Before'
$targets = @(Candidates)
foreach ($group in ($targets | Group-Object Name)) { Write-Host "Candidate: $($group.Name), $($group.Count) processes" }
if (!$Apply) {
    Write-Host 'Preview only. Save work and end calls first. -Apply requests window closure, then runs Start-BXD.cmd unless -CleanOnly is specified.'
    return
}
foreach ($t in $targets) {
    $p = Get-Process -Id $t.ProcessId -ErrorAction SilentlyContinue
    if (!$p -or $p.MainWindowHandle -eq 0 -or $p.SessionId -ne $session -or $p.Path -ne $t.ExecutablePath -or
        $p.StartTime -gt $t.CreationDate.AddSeconds(1)) { continue }
    if ($PSCmdlet.ShouldProcess($t.Name, 'Request normal close')) { [void]$p.CloseMainWindow() }
}
if ($targets.Count -and !$WhatIfPreference) {
    Start-Sleep -Seconds 4
    foreach ($group in (Candidates | Group-Object Name)) { Write-Warning "Still running: $($group.Name). Exit manually if needed." }
}
Memory 'After cleanup'
if ($CleanOnly) { return }
if ((Get-Process bxd,bxd-muse -ErrorAction SilentlyContinue) -or (Get-NetTCPConnection -State Listen | Where-Object LocalPort -eq 8080)) {
    Write-Host 'BXD or a listener on port 8080 already exists. No restart.'
    return
}
if ($PSCmdlet.ShouldProcess('BXD Muse', 'Start on 127.0.0.1:8080')) {
    & "$PSScriptRoot\Start-BXD.cmd"
    exit $LASTEXITCODE
}
