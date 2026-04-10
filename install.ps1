# =============================================================
#  Audio_Transkription_Notes_Pipeline - install.ps1
#  PowerShell 7+ assumed
#  One-shot dependency installer.
#
#  Usage:
#    .\install.ps1              # Core deps + CPU torch + whisperx
#    .\install.ps1 -GPU         # Core deps + CUDA torch + whisperx
#    .\install.ps1 -CoreOnly    # Core deps only (no torch/whisperx)
#    .\install.ps1 -Verify      # Verify installed packages
# =============================================================
param(
    [switch]$GPU,
    [switch]$CoreOnly,
    [switch]$Verify
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$Python = "C:\Python\Python311\python.exe"

function Write-Step { param([string]$Msg) Write-Host "`n=== $Msg ===" -ForegroundColor Cyan }
function Write-OK   { param([string]$Msg) Write-Host "  OK  $Msg" -ForegroundColor Green }
function Write-Fail { param([string]$Msg) Write-Host "  FAIL  $Msg" -ForegroundColor Red }

if (-not (Test-Path -LiteralPath $Python)) {
    Write-Fail "Python not found at $Python"
    Write-Host "Edit the `$Python variable in install.ps1 if your path differs." -ForegroundColor Yellow
    exit 1
}
$version = & $Python --version 2>&1
Write-Host "Using: $Python ($version)" -ForegroundColor White

# --- Verify mode ---
if ($Verify) {
    Write-Step "Verifying installed packages"
    $checks = @(
        @{ Module = "whisperx";  Label = "whisperx" },
        @{ Module = "torch";     Label = "torch" },
        @{ Module = "torchaudio";Label = "torchaudio" }
    )
    $allOK = $true
    foreach ($c in $checks) {
        & $Python -c "import $($c.Module)" 2>$null
        if ($LASTEXITCODE -eq 0) { Write-OK $c.Label }
        else { Write-Fail "$($c.Label) — not found"; $allOK = $false }
    }
    # Check Node.js + docx
    $nodeOK = (Get-Command node -ErrorAction SilentlyContinue) -ne $null
    if ($nodeOK) { Write-OK "Node.js" } else { Write-Fail "Node.js — not found (needed for .docx output)" }
    $docxOK = Test-Path "node_modules\docx"
    if ($docxOK) { Write-OK "docx (npm)" } else { Write-Fail "docx (npm) — run: npm install docx" }
    # CUDA check
    & $Python -c "import torch; print('  CUDA available:', torch.cuda.is_available())" 2>$null
    if ($allOK) { Write-Host "`nAll core packages verified." -ForegroundColor Green }
    else { Write-Host "`nSome packages missing. Run .\install.ps1 to fix." -ForegroundColor Yellow }
    exit 0
}

# --- Step 1: pip upgrade ---
Write-Step "Upgrading pip"
& $Python -m pip install --upgrade pip
Write-OK "pip upgraded."

# --- Step 2: torch ---
Write-Step "Installing torch + torchaudio"
if ($GPU) {
    Write-Host "  GPU mode: installing CUDA 12.8 variant." -ForegroundColor Yellow
    Write-Host "  Ensure CUDA 12.8 toolkit is installed: https://developer.nvidia.com/cuda-downloads" -ForegroundColor Yellow
    & $Python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
} else {
    Write-Host "  CPU mode (default). Use -GPU flag for CUDA variant." -ForegroundColor Yellow
    & $Python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
}
if ($LASTEXITCODE -ne 0) { Write-Fail "torch install failed."; exit 1 }
Write-OK "torch installed."

# --- Step 3: whisperx ---
Write-Step "Installing whisperx 3.8.5"
& $Python -m pip install "whisperx==3.8.5"
if ($LASTEXITCODE -ne 0) { Write-Fail "whisperx install failed."; exit 1 }
Write-OK "whisperx installed."

# --- Step 3b: torchcodec fix ---
# whisperx 3.8.5 downgrades torchcodec; restore compatible version.
Write-Step "Restoring torchcodec 0.10.0 (whisperx compatibility fix)"
if ($GPU) {
    & $Python -m pip install "torchcodec==0.10.0" --index-url https://download.pytorch.org/whl/cu128
} else {
    & $Python -m pip install "torchcodec==0.10.0" --index-url https://download.pytorch.org/whl/cpu
}
if ($LASTEXITCODE -ne 0) {
    Write-Host "  torchcodec restore failed (non-fatal). whisperx will use PyAV for audio." -ForegroundColor Yellow
} else {
    Write-OK "torchcodec 0.10.0 restored."
}

if ($CoreOnly) {
    Write-Host "`nDone (core only). Skipping Node.js check." -ForegroundColor Yellow
    exit 0
}

# --- Step 4: Node.js + docx ---
Write-Step "Checking Node.js + docx (required for Word output)"
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Host "  Node.js not found. Download from https://nodejs.org" -ForegroundColor Yellow
    Write-Host "  After installing, run: npm install docx" -ForegroundColor Yellow
} else {
    Write-OK "Node.js found: $(node --version)"
    if (-not (Test-Path "node_modules\docx")) {
        Write-Host "  Installing docx npm package..." -ForegroundColor Yellow
        npm install docx
        if ($LASTEXITCODE -eq 0) { Write-OK "docx installed." }
        else { Write-Host "  npm install docx failed — Word output will be unavailable." -ForegroundColor Yellow }
    } else {
        Write-OK "docx (npm) already installed."
    }
}

# --- Final verification ---
Write-Step "Final import check"
& $Python -c "
import torch, whisperx
print(f'torch {torch.__version__}  |  CUDA: {torch.cuda.is_available()}')
print('whisperx: OK')
"
if ($LASTEXITCODE -ne 0) { Write-Fail "Final import check failed."; exit 1 }

Write-Host "`n=== Audio_Transkription_Notes_Pipeline install complete ===" -ForegroundColor Green
Write-Host "Next steps:" -ForegroundColor White
Write-Host "  1. Copy keys.cfg.example to keys.cfg and fill in your values" -ForegroundColor White
Write-Host "  2. Copy vocabulary.py.example to vocabulary.py and add your terms" -ForegroundColor White
Write-Host "  3. Run a test:" -ForegroundColor White
Write-Host "     C:\Python\Python311\python.exe pipeline.py --no-summary your_file.mp4" -ForegroundColor White
Write-Host "  4. Verify the transcript log:" -ForegroundColor White
Write-Host "     C:\Python\Python311\python.exe db.py" -ForegroundColor White
