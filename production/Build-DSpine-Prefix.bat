@echo off
setlocal
set "ROOT=I:\Bonsai-Project\ninfer-dspine-kvmem"
set "BUILD=%ROOT%\build-dspine-sm86"
set "OUT=I:\Bonsai-Project\Bonsai-App\engines\dspine-sm86-prefix"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 ( echo [ERR] vcvars64 failed & exit /b 1 )
set "CL=/MP2"
ninja -j10 -C "%BUILD%" ninfer-serve
if errorlevel 1 ( echo [ERR] build failed & exit /b 1 )
if not exist "%OUT%" mkdir "%OUT%"
copy /Y "%BUILD%\apps\ninfer-serve.exe" "%OUT%\ninfer-serve.exe"
if errorlevel 1 ( echo [ERR] executable copy failed & exit /b 1 )
copy /Y "I:\Bonsai-Project\Bonsai-App\engines\dspine-sm86\*.dll" "%OUT%\"
if errorlevel 1 ( echo [ERR] runtime DLL copy failed & exit /b 1 )
echo Built: %OUT%\ninfer-serve.exe
exit /b 0
