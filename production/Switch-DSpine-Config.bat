@echo off
setlocal
set "CONFIG=%~1"
if "%CONFIG%"=="" ( echo Usage: Switch-DSpine-Config.bat config-path & exit /b 2 )
if not exist "%CONFIG%" set "CONFIG=%~dp0%CONFIG%"
for %%I in ("%CONFIG%") do set "CONFIG=%%~fI"
set "SUP=I:\Bonsai-Project\ninfer-dspine-kvmem\production\production_supervisor.py"
set "DEFAULT=I:\Bonsai-Project\ninfer-dspine-kvmem\production\dspine-production.json"
set "INSTALL=I:\Bonsai-Project\ninfer-dspine-kvmem\production\Install-DSpine-ProdTask.bat"
py -3 -u "%SUP%" stop --config "%DEFAULT%"
if errorlevel 1 exit /b 1
call "%INSTALL%" "%CONFIG%"
if errorlevel 1 exit /b 1
schtasks.exe /Run /TN "BonsaiDSpineProd"
if errorlevel 1 exit /b 1
py -3 -u "%SUP%" wait --config "%CONFIG%" --timeout 150
exit /b %ERRORLEVEL%
