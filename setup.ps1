# PowerShell 5.1 setup script for YOLO training environment (.venv-yolo)
$ErrorActionPreference = "Stop"

if (Get-Command py -ErrorAction SilentlyContinue) {
    py -3.12 -m venv .venv-yolo
} else {
    python -m venv .venv-yolo
}

.\.venv-yolo\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126

Write-Host "Done! Activate with: .\.venv-yolo\Scripts\Activate.ps1"
