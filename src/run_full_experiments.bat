
@echo off
setlocal

echo ==========================================
echo   ELM EXPERIMENTS - IRIS + MONK1
echo ==========================================

echo.
echo [1/4] Model selection - 5 seeds
for /L %%i in (1,1,5) do (
    echo.
    echo Running model selection job %%i/5...
    python run_experiments.py --phase select --job-id %%i --num-jobs 5 --datasets iris monk1
    if errorlevel 1 goto error
)

echo.
echo [2/4] Aggregating model selection results...
python run_experiments.py --phase aggregate-selection --num-jobs 5 --datasets iris monk1
if errorlevel 1 goto error

echo.
echo [3/4] Final experiments - 25 seeds
for /L %%i in (1,1,5) do (
    echo.
    echo Running final experiment job %%i/5...
    python run_experiments.py --phase experiments --job-id %%i --num-jobs 5 --datasets iris monk1
    if errorlevel 1 goto error
)

echo.
echo [4/4] Summarizing final results...
python run_experiments.py --phase summarize --num-jobs 5 --datasets iris monk1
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
