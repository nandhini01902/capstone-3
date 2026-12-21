param(
  [int]$Documents = 100,
  [ValidateSet('easy','medium','hard')][string]$Difficulty = 'hard',
  [string]$Output = 'results_free',
  [int]$LlmMaxDocs = 20,
  [int]$JudgeMaxVisits = 100
)
$ErrorActionPreference = 'Stop'
$Python = '.\.venv\Scripts\python.exe'
$Ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
if (-not (Test-Path $Python)) { throw 'Virtual environment missing. Run .\setup_windows.ps1 first.' }
if (-not (Test-Path $Ollama)) { throw 'Ollama missing. Run: winget install --id Ollama.Ollama --exact' }
& $Ollama list
if ($LASTEXITCODE -ne 0) { throw 'Ollama is not responding.' }
$env:CAPSTONE_OLLAMA_MODEL = 'llama3.2:1b'
$env:CAPSTONE_LLM_WORKERS = '1'
& $Python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Automated tests failed.' }
& $Python -m capstone3.run_all --n-docs $Documents --difficulty $Difficulty --embedder tfidf --llm ollama --llm-max-docs $LlmMaxDocs --judge-max-visits $JudgeMaxVisits --out $Output
if ($LASTEXITCODE -ne 0) { throw 'Free local pipeline failed.' }
Write-Host "Free local run complete. See $Output\report.md"
