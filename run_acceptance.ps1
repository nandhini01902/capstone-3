param(
    [int]$Documents = 100,
    [ValidateSet('easy','medium','hard')][string]$Difficulty = 'hard'
)
$ErrorActionPreference = 'Stop'
$Python = '.\.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) { throw 'Virtual environment not found. Run .\setup_windows.ps1 first.' }
Write-Host '=== 1/2: Automated tests ===' -ForegroundColor Cyan
& $Python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Automated tests failed.' }
Write-Host '=== 2/2: Offline end-to-end acceptance run ===' -ForegroundColor Cyan
& $Python -m capstone3.run_all --n-docs $Documents --difficulty $Difficulty --embedder tfidf --llm mock --weeks 2 --docs-per-week 50 --sample-size 20 --out results_acceptance
if ($LASTEXITCODE -ne 0) { throw 'Offline pipeline failed.' }
Write-Host ''
Write-Host 'Acceptance run completed. Inspect results_acceptance\report.md and metrics.json.' -ForegroundColor Green
Write-Host 'This is an offline synthetic run: it does NOT count as real LLM or human-review evidence.' -ForegroundColor Yellow
