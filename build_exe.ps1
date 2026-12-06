# Builds BassExtractor.exe (one file, CPU-only PyTorch) from batch_extract.py into the project folder.
#
#   .\build_exe.ps1 -Python <path to a Python 3.11 python.exe>
#
# Uses its own virtual environment (CPU-only PyTorch keeps the .exe small enough for one file).
# Bundles the final weights in models\combo_s{42,7,123}.pt. Build files go to dev\build; the .exe is
# written to the project folder.
param(
    [string]$Python = "python",
    [string]$BuildEnv = "$env:USERPROFILE\.venvs\bassunet_build"
)
# Failures are caught through $LASTEXITCODE: PyInstaller logs to stderr, which Windows PowerShell
# would treat as an error under $ErrorActionPreference = "Stop".
Set-Location $PSScriptRoot
$py = Join-Path $BuildEnv "Scripts\python.exe"

foreach ($seed in 42, 7, 123) {
    if (-not (Test-Path "models\combo_s$seed.pt")) { throw "Missing models\combo_s$seed.pt" }
}
if (-not (Test-Path $py)) {
    & $Python -m venv $BuildEnv
    if ($LASTEXITCODE) { throw "Could not create $BuildEnv" }
}
& $py -m pip install --upgrade pip
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install numpy scipy soundfile imageio-ffmpeg pyinstaller
if ($LASTEXITCODE) { throw "pip install failed" }

& $py -m PyInstaller --noconfirm --clean --onefile --windowed --name BassExtractor `
    --add-data "$PSScriptRoot\models;models" `
    --collect-data imageio_ffmpeg `
    --exclude-module matplotlib --exclude-module tensorboard --exclude-module IPython `
    --distpath $PSScriptRoot --workpath "$PSScriptRoot\dev\build" --specpath "$PSScriptRoot\dev\build" `
    batch_extract.py
if ($LASTEXITCODE) { throw "PyInstaller failed" }
Write-Output "Built $PSScriptRoot\BassExtractor.exe"
