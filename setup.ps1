[CmdletBinding()]
param(
    [ValidateSet('auto', 'low_4gb', 'gtx_pascal', 'mid_6gb', 'rtx_8gb', 'rtx_high', 'vulkan_fallback')]
    [string]$Profile = 'auto',

    [ValidateSet('auto', 'cuda-12.4', 'cuda-13.5', 'vulkan')]
    [string]$Backend = 'auto',

    [string]$Models = 'auto',

    [switch]$IncludeMangaOcr,
    [switch]$SkipModels
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location -LiteralPath $PSScriptRoot

$env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot 'vendor\python'
$env:UV_CACHE_DIR = Join-Path $PSScriptRoot 'cache\uv'
$env:UV_LINK_MODE = 'copy'
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot 'cache\pip'
$env:PIP_CONFIG_FILE = 'NUL'
$env:HF_HOME = Join-Path $PSScriptRoot 'cache\hf'
$env:TORCH_HOME = Join-Path $PSScriptRoot 'cache\torch'
$env:TEMP = Join-Path $PSScriptRoot 'cache\tmp'
$env:TMP = $env:TEMP
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program failed (exit $LASTEXITCODE)."
    }
}

Write-Host '=== Everyweeb 1-Click Local Installer ===' -ForegroundColor Cyan

$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$portableUvDir = Join-Path $PSScriptRoot 'vendor\uv'
$portableUvExe = Join-Path $portableUvDir 'uv.exe'
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
$uvExe = if ($uvCmd) { $uvCmd.Source } elseif (Test-Path -LiteralPath $portableUvExe -PathType Leaf) { $portableUvExe } else { $null }

function Ensure-PortableUv {
    $uvVersion = '0.13.13'
    $uvUrl = "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-x86_64-pc-windows-msvc.zip"
    $uvSha = 'b656d0fee47bfac6d2656743c74131b248aaadcfa7359fa0b0c05b07d8ed576a'
    $zipPath = Join-Path $PSScriptRoot "cache\downloads\uv-$uvVersion-win64.zip"
    New-Item -ItemType Directory -Path (Split-Path $zipPath -Parent) -Force | Out-Null
    New-Item -ItemType Directory -Path $portableUvDir -Force | Out-Null
    Write-Host "  Downloading portable uv $uvVersion (zero system Python required)..." -ForegroundColor Cyan
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        Invoke-Checked $curl.Source @('-fLsS', '--retry', '3', '-o', $zipPath, $uvUrl)
    } else {
        Invoke-WebRequest -Uri $uvUrl -OutFile $zipPath -UseBasicParsing
    }
    $actual = (Get-FileHash -Algorithm SHA256 -Path $zipPath).Hash.ToLowerInvariant()
    if ($actual -ne $uvSha) {
        Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue
        throw "SHA-256 mismatch for portable uv archive: expected $uvSha, got $actual"
    }
    Expand-Archive -LiteralPath $zipPath -DestinationPath $portableUvDir -Force
    if (-not (Test-Path -LiteralPath $portableUvExe -PathType Leaf)) {
        throw "Portable uv.exe missing after extraction."
    }
    return $portableUvExe
}

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    if (-not $uvExe) {
        try {
            $uvExe = Ensure-PortableUv
        } catch {
            Write-Warning "Could not download portable uv ($($_.Exception.Message)); falling back to system Python."
        }
    }
    if ($uvExe) {
        Write-Host '[1/7] Provisioning portable Python 3.11 environment (no system Python needed)...' -ForegroundColor Yellow
        Invoke-Checked $uvExe @('--no-config', 'python', 'install', '3.11.11', '--no-bin', '--no-registry')
        Invoke-Checked $uvExe @('--no-config', 'venv', '--managed-python', '--python', '3.11.11', '--seed', '.venv')
    } else {
        Write-Host '[1/7] Creating isolated Python environment via system Python...' -ForegroundColor Yellow
        $created = $false
        $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
        if ($pyLauncher) {
            foreach ($ver in @('-3.11', '-3.12')) {
                & py $ver --version *> $null
                if ($LASTEXITCODE -eq 0) {
                    Invoke-Checked py @($ver, '-m', 'venv', '.venv')
                    $created = $true
                    break
                }
            }
        }
        if (-not $created) {
            $sysPython = Get-Command python -ErrorAction SilentlyContinue
            if ($sysPython) {
                $verText = (& python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").Trim()
                if ($verText -in @('3.11', '3.12')) {
                    Invoke-Checked python @('-m', 'venv', '.venv')
                    $created = $true
                } else {
                    throw "Found Python $verText, but Everyweeb requires Python 3.11 or 3.12."
                }
            }
        }
        if (-not $created) {
            throw 'Could not bootstrap portable uv or locate Python 3.11/3.12. Check your internet connection and re-run setup.ps1.'
        }
    }
}

Write-Host '[2/7] Detecting NVIDIA GPU, VRAM, and compute capability...' -ForegroundColor Yellow
$hwJson = & $venvPython -X utf8 -m app.hardware --profile $Profile --backend $Backend --json --save
if ($LASTEXITCODE -ne 0) {
    throw 'Hardware detection failed.'
}
$hw = $hwJson | ConvertFrom-Json
$detectedProfile = $hw.profile
$torchIndex = $detectedProfile.torch_index
$torchPkgs = @($detectedProfile.torch_packages)
$llamaBackend = $detectedProfile.llama_backend

if ($hw.gpu) {
    Write-Host ("  GPU     : {0} ({1} MB VRAM, CC {2}, Driver {3})" -f $hw.gpu.name, $hw.gpu.vram_total_mb, $hw.gpu.compute_capability, $hw.gpu.driver_version)
} else {
    Write-Host '  GPU     : No NVIDIA CUDA GPU detected (using Vulkan / CPU fallback)'
}
Write-Host ("  Profile : {0} | PyTorch={1} | llama.cpp={2} | Default LLM={3}" -f $detectedProfile.name, $torchIndex, $llamaBackend, $detectedProfile.default_model)

Write-Host "[3/7] Installing PyTorch ($torchIndex)..." -ForegroundColor Yellow
$torchUrl = "https://download.pytorch.org/whl/$torchIndex"
Invoke-Checked $venvPython (@('-m', 'pip', '--disable-pip-version-check', 'install', '--upgrade') + $torchPkgs + @('--index-url', $torchUrl))

Write-Host '[4/7] Installing Everyweeb runtime dependencies...' -ForegroundColor Yellow
if ($uvExe) {
    Invoke-Checked $uvExe @('--no-config', 'pip', 'install', '--python', $venvPython, '-r', 'requirements.txt')
} else {
    Invoke-Checked $venvPython @('-m', 'pip', '--disable-pip-version-check', 'install', '-r', 'requirements.txt')
}

Write-Host '[5/7] Verifying PyTorch runtime & GPU kernel execution...' -ForegroundColor Yellow
Invoke-Checked $venvPython @('-X', 'utf8', '-m', 'app.hardware', '--profile', $detectedProfile.name, '--backend', $llamaBackend, '--verify')

Write-Host '[6/7] Downloading verified llama.cpp binaries, fonts, and models (SHA-256)...' -ForegroundColor Yellow
$assetArgs = @('-X', 'utf8', '-u', '-m', 'app.assets')
if ($SkipModels) {
    Invoke-Checked $venvPython ($assetArgs + @('source', '--backend', $llamaBackend))
    Invoke-Checked $venvPython ($assetArgs + @('llama', '--backend', $llamaBackend))
} else {
    $allArgs = $assetArgs + @('all', '--backend', $llamaBackend, '--models', $Models)
    if ($IncludeMangaOcr) { $allArgs += '--include-manga-ocr' }
    Invoke-Checked $venvPython $allArgs
}

Write-Host '[7/7] Building native Windows System Tray launcher (EveryweebTray.exe)...' -ForegroundColor Yellow
$trayBuilder = Join-Path $PSScriptRoot 'tray\Build-EveryweebTray.ps1'
if (Test-Path -LiteralPath $trayBuilder -PathType Leaf) {
    try {
        & $trayBuilder
    } catch {
        Write-Warning "Could not build EveryweebTray.exe ($($_.Exception.Message)). You can still launch via Start-Live-Server.bat."
    }
}

Write-Host ''
Write-Host 'Setup complete!' -ForegroundColor Green
Write-Host 'Next steps:'
Write-Host '  1. Double-click EveryweebTray.exe (no console window) or Start-Live-Server.bat -> opens http://127.0.0.1:8765'
Write-Host '  2. Load the extension/ folder as an unpacked extension in Chrome, Edge, or Brave.'
Write-Host '  3. Optional CLI folder mode: .\Translate-Folder.ps1 "C:\path\to\chapter" -TargetLang en'
