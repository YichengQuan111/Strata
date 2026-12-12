@echo off
pwsh.exe -NoLogo -NoProfile -File "%~dp0stop.ps1" %*
exit /b %errorlevel%
