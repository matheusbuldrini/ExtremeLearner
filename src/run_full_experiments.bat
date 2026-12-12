
@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
powershell -NoProfile -Command "$resultsPath = Join-Path $env:SCRIPT_DIR 'results'; if (Test-Path -LiteralPath $resultsPath) { $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'; Rename-Item -LiteralPath $resultsPath -NewName ('results_' + $timestamp) -ErrorAction Stop; Write-Host ('Previous results moved to results_' + $timestamp) }"
if errorlevel 1 goto error

set "DATASETS=%*"
if not defined DATASETS set "DATASETS=iris monk1"

echo ==========================================
echo   ELM EXPERIMENTS - %DATASETS%
echo ==========================================

echo.
echo [1/4] Model selection - 5 seeds
call :run_parallel select
if errorlevel 1 goto error

echo.
echo [2/4] Aggregating model selection results...
python run_experiments.py --phase aggregate-selection --num-jobs 5 --datasets %DATASETS%
if errorlevel 1 goto error

echo.
echo [3/4] Final experiments - 25 seeds
call :run_parallel experiments
if errorlevel 1 goto error

echo.
echo [4/4] Summarizing final results...
python run_experiments.py --phase summarize --num-jobs 5 --datasets %DATASETS%
if errorlevel 1 goto error

echo.
echo Best result by mean test accuracy:
python -c "import json; from pathlib import Path; data=json.loads(Path('results/experiment_summary.json').read_text(encoding='utf-8')); best=max(((entry['mean_test_accuracy'], dataset, entry) for dataset, summary in data.items() for entries in summary.values() for entry in entries), key=lambda item: item[0]); print(f'Dataset: {best[1]}'); print(json.dumps(best[2], indent=2))"
if errorlevel 1 goto error

echo.
echo ==========================================
echo   ALL EXPERIMENTS COMPLETED SUCCESSFULLY
echo ==========================================
pause
exit /b 0

:error
echo.
echo ==========================================
echo   ERROR: EXPERIMENTS STOPPED
echo   Check the output above.
echo ==========================================
pause
exit /b 1

:run_parallel
set "PHASE=%~1"
powershell -NoProfile -Command "$ErrorActionPreference = 'Stop'; $processes = 1..5 | ForEach-Object { Start-Process -FilePath 'python' -ArgumentList ('run_experiments.py --phase {0} --job-id {1} --num-jobs 5 --datasets {2}' -f $env:PHASE, $_, $env:DATASETS) -NoNewWindow -PassThru }; $processes | Wait-Process; if ($processes | Where-Object { $_.ExitCode -ne 0 }) { exit 1 }"
exit /b %errorlevel%
