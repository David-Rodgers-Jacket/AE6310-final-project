@echo off
setlocal

call "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" -arch=amd64
if errorlevel 1 exit /b %errorlevel%

set "TEMP=%CD%\.tmp"
set "TMP=%CD%\.tmp"

where cl
where nmake

".\.venv\Scripts\python.exe" -m pip install -e external\amigo
