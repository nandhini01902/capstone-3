# Start here

1. Extract this ZIP.
2. Open PowerShell in the extracted `capstone3` directory.
3. Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
4. Run `./setup_windows.ps1`.
5. Run `./.venv/Scripts/python.exe -m pytest -q`.
6. Run `./run_offline_windows.ps1 -Documents 400 -Difficulty hard`.
7. Read `results_offline/report.md`.
8. For the real model comparison and real LLM judge, follow README sections 3–5. These require model downloads, an API key, and approved human-reviewed labels.

The included synthetic reports are not evidence of real-world medical-record performance. Do not report mock LLM or simulated human-label results as real.

## Final package verification

See `ASSIGNMENT_IMPLEMENTATION_MATRIX.md` for requirement-to-code traceability and `DELIVERY_VERIFICATION.md` for the tests and offline end-to-end run completed for this package. Use `run_acceptance.ps1` for a repeatable Windows test + smoke run. Its mock/synthetic results are not real LLM or human-review evidence.
