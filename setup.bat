@echo off
title Morphcast installer
REM ============================================================
REM  Morphcast one-click installer (Windows)
REM  Double-click this file, or run from PowerShell:  .\setup.bat
REM
REM    setup.bat                    core deps + ALL model tiers (full download)
REM                                 An NVIDIA GPU is detected automatically and
REM                                 CUDA torch is installed with it.
REM    setup.bat --with-gpu         force CUDA torch install (skip detection)
REM    setup.bat --no-gpu           never install CUDA torch
REM    setup.bat --tier realtime    only the realtime weights (~2.5 GB)
REM    setup.bat --tier gguf        quantised Lucy/Qwen weights (~15 GB)
REM    setup.bat --no-models        skip the model download step
REM    setup.bat --dev-license      OWNER ONLY: self-issue a dev license
REM  Model downloads are resumable: re-running setup.bat never
REM  re-downloads files that already finished.
REM ============================================================
setlocal enabledelayedexpansion

REM Work from this script's own folder. Double-click / "Run as admin" can
REM start in C:\Windows\System32, which would break every relative path.
cd /d "%~dp0"

REM Guard: double-clicking setup.bat while still inside the Explorer zip
REM view only unpacks this one .bat to a temp folder - say so clearly.
if not exist "morphcast\__init__.py" (
  echo This folder does not look like an extracted Morphcast package.
  echo.
  echo Most common cause: you double-clicked setup.bat while still inside
  echo the .zip window in Explorer. Windows only unpacks this one .bat to
  echo a temp folder and the rest of the app is missing.
  echo.
  echo Fix: extract the WHOLE zip first ^(right-click the zip - Extract All^),
  echo open the extracted "morphcast" folder, then run setup.bat there.
  pause
  exit /b 1
)

set TIER=all
set WITH_GPU=0
set NO_GPU=0
set NO_MODELS=0
set DEV_LICENSE=0
:parse
if "%~1"=="" goto parsed
set "arg=%~1"
if /I "%arg%"=="--with-gpu" set WITH_GPU=1
if /I "%arg%"=="--no-gpu" set NO_GPU=1
if /I "%arg%"=="--no-models" set NO_MODELS=1
if /I "%arg%"=="--dev-license" set DEV_LICENSE=1
if /I "%arg:~0,7%"=="--tier=" set "TIER=%arg:~7%"
if /I "%arg%"=="--tier" ( set "TIER=%~2" & shift )
shift
goto parse
:parsed

echo == Morphcast installer =============================================

REM ---------------------------------------------------------------------
REM Find a usable Python 3.10+ without relying on PATH. The Microsoft
REM Store "app execution alias" stub intercepts the plain "python" command
REM on many fresh PCs and always reports "Python was not found" - so we
REM probe the py launcher, known install folders, and only then PATH names.
REM Version pins run oldest-first on purpose: mature Pythons have binary
REM wheels (PySide6, opencv, numpy) ready; brand-new releases often don't.
REM ---------------------------------------------------------------------
set "PY="
call :trycmd py -3.10
call :trycmd py -3.11
call :trycmd py -3.12
call :trycmd py -3.13
call :trycmd py -3.14
call :trycmd py -3.15
call :trycmd py
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do call :tryexe "%%~D\python.exe"
for /d %%D in ("%ProgramFiles%\Python3*") do call :tryexe "%%~D\python.exe"
for /d %%D in ("C:\Python3*") do call :tryexe "%%~D\python.exe"
if exist "%LOCALAPPDATA%\Programs\Python\Launcher\py.exe" call :trypypath "%LOCALAPPDATA%\Programs\Python\Launcher\py.exe"
call :trycmd python
call :trycmd python3

if not defined PY (
  echo.
  echo No usable Python 3.10+ was found by the installer.
  echo.
  if exist "%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe" (
    echo NOTE: this PC has the Microsoft Store "python" shortcut enabled.
    echo It intercepts the python command and pretends Python is missing,
    echo even when real Pythons are installed. Fix in one minute:
    echo.
    echo   1. Press Start, type:  manage app execution aliases   and open it
       echo   2. Turn OFF the switches next to python.exe and python3.exe
    echo   3. Run setup.bat again - it will find your real Python itself.
    echo.
  )
  echo If Python really is not installed, get it from
  echo https://www.python.org/downloads/ and tick "Add python.exe to PATH"
  echo on the first installer screen, then run setup.bat again.
  pause
  exit /b 1
)

echo Using Python: %PY%
"%PY%" --version

echo 1/6  creating virtual environment .venv
"%PY%" -m venv .venv
if not exist .venv\Scripts\activate.bat (
  echo venv creation failed - delete any partial .venv folder and re-run.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat

echo 2/6  upgrading pip
pip install --upgrade pip wheel >nul

echo 3/6  installing core dependencies - a few minutes on the first run
pip install -r requirements.txt
python -c "import numpy, cv2" || (
  echo.
  echo Core dependencies failed to install. Two usual causes:
  echo   1. No internet / blocked connection - check it and re-run setup.bat.
  echo   2. This Python release is too new for some packages - then install
  echo      Python 3.10-3.13 from https://www.python.org/downloads/ and
  echo      re-run setup.bat.
  pause
  exit /b 1
)

REM The diffusion engines (Lucy Edit / Qwen / Rival RT / LTX) need the
REM diffusers stack. requirements.txt pins diffusers^>=0.38 because the
REM LucyEditPipeline class first shipped there - older installs failed with
REM "load failed: needs a recent diffusers" while every weight sat FOUND on
REM disk (v1.9.1 field report). pip upgrades the libraries IN PLACE; the
REM model weights in models\hf are never touched by this step.
echo 3b/6 verifying diffusion-engine libraries
python -c "import diffusers, transformers, accelerate" || (
  echo.
  echo The diffusion-engine libraries did not install cleanly. The Lucy Edit,
  echo Qwen and Rival RT engines cannot load without them.
  echo Fix: check your internet connection, then re-run setup.bat. Model
  echo weights already in models\hf are NOT re-downloaded.
  pause
  exit /b 1
)
python -c "from diffusers import LucyEditPipeline" 2>nul || (
  echo      diffusers lacks LucyEditPipeline ^(needs 0.38+^) - upgrading...
  pip install -U "diffusers>=0.38"
  python -c "from diffusers import LucyEditPipeline" || (
    echo      WARNING: Lucy Edit will not load until diffusers 0.38+ installs.
    echo      Qwen / Rival RT / LTX still work. Re-run setup.bat to retry.
  )
)
python -c "import diffusers; print('     diffusers', diffusers.__version__, '- Lucy/Qwen/Rival engines ready to load')"

REM Without torch EVERY diffusion engine fails to load ("load failed:
REM No module named torch") and the GPU sits at 0% - the classic
REM "nothing loads" report. Detect the NVIDIA GPU via nvidia-smi and
REM install the matching CUDA build automatically. torchvision is
REM installed FROM THE SAME index on purpose: diffusers 0.38+ warns
REM "'CLIPImageProcessor' requires torchvision (not installed)" without
REM it, and mixing a CPU torchvision with a CUDA torch breaks both.
echo 4/6  GPU check ^(CUDA torch for the diffusion engines^)
set CUDA_TORCH=0
set "GPU_INFO="
if "%NO_GPU%"=="1" (
  echo      skipped --no-gpu. Re-run with --with-gpu for diffusion engines.
  goto gpu_done
)
if "%WITH_GPU%"=="1" set CUDA_TORCH=1
if "%CUDA_TORCH%"=="0" nvidia-smi --query-gpu=name --format=csv,noheader >nul 2>nul && set CUDA_TORCH=1
if "%CUDA_TORCH%"=="0" (
  echo      no NVIDIA GPU detected - the Lightweight engine still runs on CPU.
  echo      Have an NVIDIA card anyway? Install CUDA torch:  setup.bat --with-gpu
  goto gpu_done
)
for /f "delims=" %%G in ('nvidia-smi --query-gpu=name^,memory.total --format^=csv^,noheader 2^>nul') do set "GPU_INFO=%%G"
if not defined GPU_INFO set "GPU_INFO=NVIDIA GPU"
echo      detected: %GPU_INFO%
echo      installing CUDA torch + torchvision - a ~2.5 GB download, one-time...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -c "import torch, torchvision" 2>nul || (
  echo      CUDA stack did not import - retrying once...
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
)
python -c "import torch, torchvision" 2>nul || echo      WARNING: torch/torchvision are not importable yet - diffusion engines will fall back to the baseline until they install cleanly. Re-run setup.bat to retry.
echo      VRAM guide: 6-8 GB - StreamDiffusion realtime; 8-16 GB - Rival RT;
echo                  12 GB+ - GGUF engines ^(tick Low VRAM for smaller cards^)
:gpu_done

echo 5/6  model weights ^(tier: %TIER% - ALL engines by default^)
echo      tip: set MORPHCAST_HF_MIRROR_OWNER=yourname before this step to pull
echo      weights from your own Hugging Face mirror - see the README section
echo      "Your own Hugging Face mirror". Official repos stay the fallback.
if "%NO_MODELS%"=="0" (
  call :download_models
) else (
  echo skipped --no-models. Later: python scripts\download_models.py --status
)

echo 6/6  license
if "%DEV_LICENSE%"=="1" goto devlicense
python -m morphcast --license-status
if errorlevel 1 (
  echo.
  echo This machine is not activated yet. That is normal for a fresh install.
  echo When you receive your license key, activate with:
  echo     python -m morphcast --activate YOUR-KEY
  echo or paste the key into the LICENSE panel inside the app.
)
goto license_done

:devlicense
REM Owner machine only: issuer key + 10-year dev license. Buyer machines
REM must NOT self-issue - their keys come from the license server.
if not exist issuer\private-key.json python issuer\licensectl.py keygen
python -m morphcast --license-status >nul 2>nul
if errorlevel 1 (
  for /f "tokens=*" %%i in ('python issuer\licensectl.py issue --days 3650 --note dev-machine ^| findstr /b "MC1."') do set TOKEN=%%i
  python -m morphcast --activate "!TOKEN!" || echo license activation skipped - activate later: python -m morphcast --activate ^<KEY^>
) else (
  echo license already active on this machine
)
:license_done

echo.
echo Done. Disk notes: this app folder (.venv + code) is about 1 GB, plus ~2.5 GB
echo CUDA torch when an NVIDIA GPU was detected. Model weights live INSIDE this
echo folder now: models\hf\  - on the first app start of this version anything
echo still in the old location (C:\Users\YourName\.cache\huggingface\hub) is
echo MOVED in automatically, nothing is re-downloaded.
echo The full 'all' tier is ~120 GB on disk across every engine. Interrupted
echo downloads resume: just re-run setup.bat - finished files are skipped.
echo Low on space? python scripts\download_models.py --prune deletes partial
echo files; --adopt finishes the move by hand if the automatic one was skipped.
echo Later sessions: double-click run.bat to start the app.
echo.

REM Offer to start the app now so the double-click flow is one-click.
set LAUNCH=Y
set /p LAUNCH="Launch Morphcast now? [Y/n] "
if /I "%LAUNCH%"=="n" (
  echo Setup finished. You can start Morphcast later with run.bat.
  pause
  goto :eof
)
echo starting Morphcast desktop app...
python -m morphcast
if errorlevel 1 (
  echo.
  echo Morphcast exited with an error. Screenshot this window and report it.
  if exist morphcast.log echo The crash log morphcast.log in this folder holds the full traceback - include it in the report.
)
pause
exit /b 0

REM ---------------------------------------------------------------------
REM Model download (tier set by --tier, default: ALL models).
REM Resumable by design: finished files are skipped on every re-run.
REM ---------------------------------------------------------------------
:download_models
echo      checking what is already on disk...
python scripts\download_models.py --status --tier %TIER%
echo      downloading - safe to interrupt, re-run setup.bat to resume...
python scripts\download_models.py --tier %TIER%
if errorlevel 1 (
  echo      first pass stopped - retrying once; it resumes where it left off...
  python scripts\download_models.py --tier %TIER%
)
if errorlevel 1 (
  echo      download incomplete - re-run setup.bat anytime to resume; finished
  echo      files are never re-downloaded. Or run:
  echo        python scripts\download_models.py --tier %TIER%
)
echo      final weights status:
python scripts\download_models.py --status --tier %TIER%
if errorlevel 1 echo NOTE: weights are optional for the baseline engine - the app runs without them. Re-run setup.bat anytime to resume.
goto :eof

REM ---------------------------------------------------------------------
REM Interpreter probe helpers. Each returns without touching PY on failure.
REM ---------------------------------------------------------------------
:trycmd  REM %* = command line, e.g.  py -3.10   or   python
if defined PY goto :eof
%* -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>nul
if errorlevel 1 goto :eof
for /f "delims=" %%X in ('%* -c "import sys; print(sys.executable)" 2^>nul') do set "PY=%%X"
goto :eof

:tryexe  REM %1 = quoted full path to a python.exe
if defined PY goto :eof
if not exist %1 goto :eof
"%~1" -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>nul
if errorlevel 1 goto :eof
set "PY=%~1"
goto :eof

:trypypath  REM %1 = quoted full path to a py.exe launcher
if defined PY goto :eof
for %%V in (3.10 3.11 3.12 3.13 3.14 3.15) do (
  if not defined PY (
    "%~1" -%%V -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>nul
    if not errorlevel 1 for /f "delims=" %%X in ('"%~1" -%%V -c "import sys; print(sys.executable)" 2^>nul') do set "PY=%%X"
  )
)
goto :eof
