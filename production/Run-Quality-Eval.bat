@echo off
setlocal
set "NAME=%~1"
if "%NAME%"=="" ( echo Usage: Run-Quality-Eval.bat name & exit /b 2 )
set "RUNNER=I:\Bonsai-Project\ninfer-dspine-kvmem\production\run_quality_eval.py"
set "OUTDIR=I:\Bonsai-Project\ninfer-dspine-kvmem\production\evals\results"
if not exist "%OUTDIR%" mkdir "%OUTDIR%"
py -3 -u "%RUNNER%" --name "%NAME%" > "%OUTDIR%\%NAME%-task.log" 2>&1
exit /b %ERRORLEVEL%
