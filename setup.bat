@echo off
REM Morphcast one-click installer (Windows).
REM Run from PowerShell:  .\setup.bat
REM Or double-click it in Explorer.
REM
REM   setup.bat                        core + model download (realtime tier)
REM   setup.bat --with-gpu             also install CUDA torch (NVIDIA)
REM   setup.bat --tier gguf            install + download this weight tier
REM   setup.bat --tier=keyframe        same, equals form
REM   setup.bat --no-models            skip the model download step
setlocal enabledelayedexpansion

set TIER=realtime
set WITH_GPU=0
set NO_MODELS=0
:parse
if "%~1"=="" goto parsed
set "arg=%~1"
if /I "%arg%"=="--with-gpu" set WITH_GPU=1
if /I "%arg%"=="--no-models" set NO_MODELS=1
if /I "%arg:~0,7%"=="--tier=" set "TIER=%arg:~7%"
if /I "%arg%"=="--tier" ( set "TIER=%~2" & shift )
shift
goto parse
:parsed

echo == Morphcast installer =============================================
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10+ from https://python.org
  echo and tick "Add python.exe to PATH" during setup, then re-run.
  pause
  exit /b 1
)
python -c "import sys; assert sys.version_info >= (3, 10)" || (
  echo Python 3.10+ is required. Found:
  python --version
  pause
  exit /b 1
)

echo 1/6  creating virtual environment .venv
python -m venv .venv
if not exist .venv\Scripts\activate.bat (
  echo venv creation failed - delete any partial .venv folder and re-run.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat

echo 2/6  upgrading pip
pip install --upgrade pip wheel >nul

echo 3/6  installing core dependencies
pip install -r requirements.txt

if "%WITH_GPU%"=="1" (
  echo 4/6  installing CUDA torch ^(NVIDIA GPU^)
  pip install torch --index-url https://download.pytorch.org/whl/cu124
) else (
  echo 4/6  skipping CUDA torch ^(re-run with --with-gpu for diffusion engines^)
)

echo 5/6  model weights (tier: %TIER%)
echo      tip: set MORPHCAST_HF_MIRROR_OWNER=yourname before this step to pull
echo      weights from your own Hugging Face mirror - see the README section
echo      "Your own Hugging Face mirror". Official repos stay the fallback.
if "%NO_MODELS%"=="0" (
  python scripts\download_models.py --tier %TIER% || echo model download failed or was interrupted - it is resumable, just re-run: python scripts\download_models.py --tier %TIER%
  echo.
  echo checking what actually landed on disk...
  python scripts\download_models.py --status --tier %TIER%
  if errorlevel 1 echo NOTE: weights are optional for the baseline engine - the app runs without them. Download again anytime.
) else (
  echo skipped --no-models. Later: python scripts\download_models.py --status
)

REM 6/6 license bootstrap (owner machine: issuer key + 10-year dev license.
REM For buyer machines, delete this block from the installer you ship.)
echo 6/6  license
if not exist issuer\private-key.json python issuer\licensectl.py keygen
python -m morphcast --license-status >nul 2>nul
if errorlevel 1 (
  for /f "tokens=*" %%i in ('python issuer\licensectl.py issue --days 3650 --note dev-machine ^| findstr /b "MC1."') do set TOKEN=%%i
  python -m morphcast --activate "!TOKEN!" || echo license activation skipped - activate later: python -m morphcast --activate ^<KEY^>
) else (
  echo license already active on this machine
)

echo.
echo Done. Disk notes: this app folder (.venv + code) is about 1 GB without CUDA
echo torch. Model weights do NOT live in this folder - they are cached in your
echo user profile, e.g.
echo   C:\Users\YourName\.cache\huggingface\hub  (the status table above shows it).
echo Later sessions: double-click run.bat to start the app, or activate
echo the venv yourself:
echo   PowerShell:  .\.venv\Scripts\Activate.ps1
echo   CMD:         .venv\Scripts\activate.bat
echo.

REM Offer to start the app now so the double-click flow is one-click.
set LAUNCH=Y
set /p LAUNCH="Launch Morphcast now? [Y/n] "
if /I "%LAUNCH%"=="n" goto :eof
echo starting Morphcast desktop app...
python -m morphcast
if errorlevel 1 (
  echo.
  echo Morphcast exited with an error. Screenshot this window and report it.
)
pause
