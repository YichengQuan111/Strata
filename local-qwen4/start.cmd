@echo off
call "%~dp0run.cmd" "%~dp0launch.py" %*
exit /b %errorlevel%
