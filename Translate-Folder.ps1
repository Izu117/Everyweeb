[CmdletBinding()]
param(
    [Parameter(Mandatory, Position = 0)]
    [string]$InputDir,

    [string]$OutputDir,

    [ValidateSet('auto', 'ja', 'zh-Hans')]
    [string]$Lang = 'auto',

    [ValidateSet('en', 'vi', 'es', 'pt-BR', 'id', 'fr', 'de', 'ru')]
    [string]$TargetLang = 'en',

    [string]$Model = 'auto',
    [string]$LlmUrl,
    [string]$LlmModel,

    [ValidateSet('replace', 'note', 'keep')]
    [string]$SfxMode = 'replace',

    [ValidateSet('png', 'webp')]
    [string]$Format = 'png',

    [string]$Glossary,
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Run setup.ps1 or Install.bat first.'
}

$resolvedInput = (Resolve-Path -LiteralPath $InputDir).ProviderPath
$cliArgs = @(
    '-X', 'utf8', '-u', '-m', 'app.cli', $resolvedInput,
    '--lang', $Lang,
    '--target-lang', $TargetLang,
    '--model', $Model,
    '--sfx-mode', $SfxMode,
    '--format', $Format
)
if ($OutputDir) { $cliArgs += @('--output', $OutputDir) }
if ($LlmUrl) { $cliArgs += @('--llm-url', $LlmUrl) }
if ($LlmModel) { $cliArgs += @('--llm-model', $LlmModel) }
if ($Glossary) { $cliArgs += @('--glossary', (Resolve-Path -LiteralPath $Glossary).ProviderPath) }
if ($Resume) { $cliArgs += '--resume' }

Push-Location -LiteralPath $PSScriptRoot
try {
    & $python @cliArgs
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
