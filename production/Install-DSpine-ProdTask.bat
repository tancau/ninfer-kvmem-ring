@echo off
setlocal
set "CONFIG=%~1"
if "%CONFIG%"=="" set "CONFIG=I:\Bonsai-Project\ninfer-dspine-kvmem\production\dspine-production.json"
set "PY=C:\Python314\python.exe"
set "SUP=I:\Bonsai-Project\ninfer-dspine-kvmem\production\production_supervisor.py"
schtasks.exe /Create /TN "BonsaiDSpineProd" /TR "%PY% -u %SUP% run --config %CONFIG%" /SC ONSTART /RL HIGHEST /F
exit /b %ERRORLEVEL%
