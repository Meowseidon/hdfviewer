@echo off
setlocal
set "HDFVIEWER_PYTHONW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%HDFVIEWER_PYTHONW%" set "HDFVIEWER_PYTHONW=pythonw.exe"
start "" /D "%~dp0" "%HDFVIEWER_PYTHONW%" "%~dp0main.py" %*
endlocal
