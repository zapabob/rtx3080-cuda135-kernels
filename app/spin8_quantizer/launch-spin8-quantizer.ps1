$ErrorActionPreference = 'Stop'
$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "[INFO] Launching SO(8)T Spin(8) Safetensors Quantizer Web App at http://127.0.0.1:8788 ..."
uv run --with numpy --with tqdm python "$AppDir\spin8_quantizer_app.py" --serve --port 8788 --open-browser
