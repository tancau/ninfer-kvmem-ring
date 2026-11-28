@echo off
setlocal
set "SUP=I:\Bonsai-Project\ninfer-dspine-kvmem\production\production_supervisor.py"
set "CONFIG=I:\Bonsai-Project\ninfer-dspine-kvmem\production\dspine-production.json"
py -3 -u "%SUP%" stop --config "%CONFIG%"
if errorlevel 1 exit /b 1
schtasks.exe /End /TN "BonsaiDSpineProd" >nul 2>&1
schtasks.exe /Delete /TN "BonsaiDSpineProd" /F
exit /b %ERRORLEVEL%
