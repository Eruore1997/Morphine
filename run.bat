@echo off
title Morphcast
REM Morphcast quick launcher (Windows) - double-click or run:  .\run.bat
REM Extra CLI flags pass through, e.g.:  .\run.bat --list-mics
REM                                      .\run.bat --dry-run --frames 60
setlocal

REM Work from this script's own folder regardless of how it was launched.
cd /d "%~dp0"

REM Guard: double-clicking run.bat inside the Explorer zip view only
REM unpacks this one .bat to a temp folder - say so clearly.
if not exist "morphcast\__init__.py" (
  echo This folder does not look like an extracted Morphcast package.
  echo.
  echo If you double-clicked run.bat while still inside the .zip window in
  echo Explorer, Windows only unpacked this one .bat and nothing will work.
  echo.
  echo Fix: extract the WHOLE zip first ^(right-click the zip - Extract All^),
  echo open the extracted "morphcast" folder, then run run.bat there.
  pause
  exit /b 1
)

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
  if exist morphcast.log echo The crash log morphcast.log in this folder holds the full traceback - include it in the report.
  pause
)
endlocal
