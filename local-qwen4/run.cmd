@echo off
setlocal DisableDelayedExpansion
if not defined Q4_HOME set "Q4_HOME=%~dp0..\..\Qwen4_35B_A3B"
set "PYTHONUTF8=1"
pushd "%~dp0"
"%Q4_HOME%\runtime\control\python\python.exe" -u %*
set "result=%ERRORLEVEL%"
popd
exit /b %result%
