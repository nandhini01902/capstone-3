param(
  [int]$Documents = 400,
  [ValidateSet('easy','medium','hard')][string]$Difficulty = 'hard',
  [string]$Output = 'results_offline'
)
$ErrorActionPreference = 'Stop'
$Python = '.\.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) { throw 'Virtual environment missing. Run .\setup_windows.ps1 first.' }
& $Python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Tests failed; stopping.' }
& $Python -m capstone3.run_all --n-docs $Documents --difficulty $Difficulty --embedder tfidf --llm mock --out $Output
if ($LASTEXITCODE -ne 0) { throw 'Pipeline failed.' }
Write-Host "Offline run complete. See $Output\report.md"
