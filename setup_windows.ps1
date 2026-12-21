$ErrorActionPreference = 'Stop'
if (-not (Test-Path '.venv')) { py -3.12 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
Write-Host "Core setup complete. Run: .\.venv\Scripts\python.exe -m pytest -q"
Write-Host "For SBERT/cross-encoder/Anthropic features, see requirements-optional.txt and README.md."
