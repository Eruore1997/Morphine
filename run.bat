@echo off
REM Morphcast quick launcher (Windows) - double-click or run: .\run.bat
REM Extra CLI flags pass through, e.g.:  .\run.bat --list-mics
REM                                      .\run.bat --dry-run --frames 60
setlocal

if not exist .venv\Scripts\activate.bat (
  echo No .venv found in this folder - run setup.bat first, then re-run this.
  pause
  exit /b 1
)

call .venv\Scripts\activate.bat
echo starting Morphcast desktop app - close this window to quit...
python -m morphcast %*
if errorlevel 1 (
  echo.
  echo Morphcast exited with an error. Screenshot this window and report it.
  pause
)
endlocal
