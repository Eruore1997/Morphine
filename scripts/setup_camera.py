#!/usr/bin/env python3
"""Install Morphcast's own virtual camera — no OBS required.

The camera appears in Zoom / Discord / Teams / OBS as "Morphcast Camera"
(or any name you pick with --name). It is built on Unity Capture's MIT-licensed
DirectShow filter (https://github.com/schellingb/UnityCapture), registered under
our name. Frames are delivered by pyvirtualcam's "unity" backend over shared
memory; the filter's FriendlyName is what other apps show.

Usage
  python scripts/setup_camera.py --check      # what is installed right now
  python scripts/setup_camera.py --install    # download + register (UAC prompt)
  python scripts/setup_camera.py --uninstall
  python scripts/setup_camera.py --install --name "My Cam"

Windows admin note: registering a DirectShow filter writes to HKLM, so Windows
shows one UAC prompt. Declining it simply leaves the camera uninstalled.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

UNITY_CAPTURE_ZIP = "https://github.com/schellingb/UnityCapture/archive/refs/heads/master.zip"


def drivers_root() -> Path:
    base = Path.home() / "AppData" / "Local" / "Morphcast" / "drivers"
    base.mkdir(parents=True, exist_ok=True)
    return base


def driver_install_dir() -> Path:
    return drivers_root() / "UnityCapture-master" / "Install"


def ensure_pyvirtualcam() -> bool:
    try:
        import pyvirtualcam  # noqa: F401

        return True
    except ImportError:
        print("installing pyvirtualcam (the frame sender, ~0.2 MB)...")
        ok = subprocess.run([sys.executable, "-m", "pip", "install", "pyvirtualcam"]).returncode == 0
        if not ok:
            print("pip install failed — run it manually: pip install pyvirtualcam")
        return ok


def download_driver() -> Path | None:
    target = drivers_root() / "UnityCapture-master.zip"
    if target.exists() and target.stat().st_size > 100_000:
        print(f"driver archive already present: {target}")
    else:
        print(f"downloading Unity Capture driver (~0.5 MB, MIT license)...")
        try:
            urllib.request.urlretrieve(UNITY_CAPTURE_ZIP, target)
        except Exception as exc:  # noqa: BLE001
            print(f"download failed: {exc}\n"
                  "manual route: open https://github.com/schellingb/UnityCapture "
                  "-> Code -> Download ZIP, extract anywhere, run Install\\Install.bat")
            return None
    install_dir = driver_install_dir()
    if not (install_dir / "UnityCaptureFilter64.dll").exists():
        print(f"extracting to {drivers_root()} ...")
        with zipfile.ZipFile(target) as z:
            z.extractall(drivers_root())
    dll = install_dir / "UnityCaptureFilter64.dll"
    if not dll.exists():
        print(f"unexpected archive layout (no UnityCaptureFilter64.dll in {install_dir})")
        return None
    return install_dir


def write_batch(install_dir: Path, name: str, uninstall: bool) -> Path:
    if uninstall:
        bat = install_dir / "uninstall_morphcast_camera.bat"
        bat.write_text(
            '@echo off\r\n'
            'cd /d "%~dp0"\r\n'
            'echo Removing the Morphcast virtual camera...\r\n'
            'regsvr32 /u /s "UnityCaptureFilter32.dll"\r\n'
            'regsvr32 /u /s "UnityCaptureFilter64.dll"\r\n'
            'echo Done.\r\n'
            'pause\r\n', encoding="ascii")
    else:
        bat = install_dir / "install_morphcast_camera.bat"
        # unregister any previous Unity Capture filters (default or renamed),
        # then register both bitnesses under our camera name
        bat.write_text(
            '@echo off\r\n'
            'cd /d "%~dp0"\r\n'
            f'echo Installing virtual camera "{name}" (one UAC prompt)...\r\n'
            'regsvr32 /u /s "UnityCaptureFilter32.dll"\r\n'
            'regsvr32 /u /s "UnityCaptureFilter64.dll"\r\n'
            f'regsvr32 "UnityCaptureFilter32.dll" "/i:UnityCaptureName={name}"\r\n'
            f'regsvr32 "UnityCaptureFilter64.dll" "/i:UnityCaptureName={name}"\r\n'
            f'echo Done - other apps will list the camera as "{name}".\r\n'
            'pause\r\n', encoding="ascii")
    return bat


def run_elevated(bat: Path) -> None:
    """One UAC prompt; the elevated console stays open until a key is pressed."""
    cmd = ("Start-Process -FilePath 'cmd.exe' "
           f"-ArgumentList '/c','\"{bat}\"' -Verb RunAs -Wait")
    print("a Windows UAC prompt will appear — press Yes to register the camera")
    subprocess.run(["powershell", "-NoProfile", "-Command", cmd], check=False)


def show_status() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from morphcast.output import vcam_status

    s = vcam_status()
    print("\n== virtual camera status ==")
    print(f"  pyvirtualcam (frame sender): {'yes' if s['pyvirtualcam'] else 'NO — pip install pyvirtualcam'}")
    if not s["drivers"]:
        print(f"  camera drivers: none — Zoom/Discord will NOT see a camera yet")
        print(f"  fix: python scripts/setup_camera.py --install")
    else:
        for d in s["drivers"]:
            print(f"  camera driver: {d['name']} (backend: {d['backend']})")
        print(f"  ready: pick \"{s['camera_name']}\" in Zoom / Discord / Teams")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="setup_camera", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="show driver status")
    parser.add_argument("--install", action="store_true",
                        help="download + register the Morphcast Camera driver")
    parser.add_argument("--uninstall", action="store_true", help="remove the camera again")
    parser.add_argument("--name", default="Morphcast Camera",
                        help="camera name other apps see (default: Morphcast Camera)")
    args = parser.parse_args(argv)

    if sys.platform != "win32":
        print("Windows uses this installer. On Linux: sudo apt install v4l2loopback-dkms "
              "&& sudo modprobe v4l2loopback exclusive_caps=1 card_label='Morphcast Camera'")
        show_status()
        return 0

    if args.check or not (args.install or args.uninstall):
        show_status()
        return 0

    if args.uninstall:
        install_dir = driver_install_dir()
        if not install_dir.exists():
            print("nothing to uninstall (driver folder missing)")
            show_status()
            return 0
        run_elevated(write_batch(install_dir, args.name, uninstall=True))
        show_status()
        return 0

    # --install
    if not ensure_pyvirtualcam():
        show_status()
        return 1
    install_dir = download_driver()
    if install_dir is None:
        show_status()
        return 1
    run_elevated(write_batch(install_dir, args.name, uninstall=False))
    show_status()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
