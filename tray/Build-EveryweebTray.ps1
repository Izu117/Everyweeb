[CmdletBinding()]
param(
    [string]$OutputPath = ''
)

$ErrorActionPreference = 'Stop'
if (-not $OutputPath) {
    $OutputPath = Join-Path (Split-Path $PSScriptRoot -Parent) 'EveryweebTray.exe'
}

$cscCandidates = @(
    "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
    "$env:WINDIR\Microsoft.NET\Framework\v4.0.30319\csc.exe"
)
$csc = $cscCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $csc) {
    throw "Windows .NET Framework C# compiler (csc.exe) not found."
}

$source = Join-Path $PSScriptRoot 'EveryweebTray.cs'
$icon = Join-Path $PSScriptRoot 'Everyweeb.ico'
$args = @(
    '/nologo',
    '/target:winexe',
    '/optimize+',
    "/out:$OutputPath",
    '/reference:System.dll',
    '/reference:System.Drawing.dll',
    '/reference:System.Windows.Forms.dll'
)
if (Test-Path -LiteralPath $icon -PathType Leaf) {
    $args += "/win32icon:$icon"
}
$args += $source

& $csc @args
if ($LASTEXITCODE -ne 0) {
    throw "csc.exe failed compiling EveryweebTray.exe (exit $LASTEXITCODE)."
}

$sizeKb = [math]::Round((Get-Item -LiteralPath $OutputPath).Length / 1KB, 1)
Write-Host "Built $OutputPath ($sizeKb KB)" -ForegroundColor Green
