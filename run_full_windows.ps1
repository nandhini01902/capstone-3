param(
  [int]$Documents = 1500,
  [string]$Output = 'results_full',
  [int]$LlmMaxDocs = 100,
  [int]$JudgeMaxVisits = 600,
  [int]$CrossEncoderEpochs = 2
)
$ErrorActionPreference = 'Stop'
$Python = '.\.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) { throw 'Virtual environment missing. Run .\setup_windows.ps1 first.' }
if (-not $env:ANTHROPIC_API_KEY) { throw 'Set ANTHROPIC_API_KEY in this PowerShell session before running the real LLM pipeline.' }
& $Python scripts\check_env.py
if ($LASTEXITCODE -ne 0) { throw 'One or more optional dependencies, model downloads, or API checks failed.' }
& $Python -m capstone3.run_all --n-docs $Documents --embedder sbert --cross-encoder --ce-epochs $CrossEncoderEpochs --llm anthropic --llm-max-docs $LlmMaxDocs --judge-max-visits $JudgeMaxVisits --out $Output
if ($LASTEXITCODE -ne 0) { throw 'Full pipeline failed.' }
Write-Host "Full run complete. See $Output\report.md"
