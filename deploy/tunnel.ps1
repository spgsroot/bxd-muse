# Use in a dedicated PowerShell window; closing it closes the tunnel.
param([Parameter(Mandatory=$true)][ValidatePattern('^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$')][string]$Server,
      [ValidateRange(1,65535)][int]$LocalPort=8080,[ValidateRange(1,65535)][int]$RemotePort=8080)
$ErrorActionPreference='Stop'
if (Get-NetTCPConnection -LocalPort $LocalPort -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $LocalPort is in use. Close the local BXD instance or specify another -LocalPort."
}
ssh.exe -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -L "127.0.0.1:${LocalPort}:127.0.0.1:${RemotePort}" $Server
exit $LASTEXITCODE
