"""Device fingerprint — pins a license to ONE machine.

The id is a SHA-256 over the OS machine identifier:

    Windows  HKLM\\SOFTWARE\\Microsoft\\Cryptography\\MachineGuid
    Linux    /etc/machine-id (or /var/lib/dbus/machine-id)
    macOS    IOPlatformUUID (ioreg)
    other    hostname + platform as a last resort

Reformatted as MCDEV-XXXX-XXXX-XXXX so it can be read out over the phone and
sent to the license issuer. ``MORPHCAST_DEVICE_ID`` env override exists for
tests and for moving a license between your own machines.
"""

from __future__ import annotations

import hashlib
import os
import platform
import re
import subprocess
import sys


def machine_uid() -> str:
    override = os.environ.get("MORPHCAST_DEVICE_UID", "").strip()
    if override:
        return override

    if sys.platform.startswith("win"):
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"SOFTWARE\Microsoft\Cryptography") as key:
                value, _ = winreg.QueryValueEx(key, "MachineGuid")
                return str(value)
        except Exception:  # noqa: BLE001 — restricted registry, containers
            pass

    elif sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                capture_output=True, text=True, timeout=5, check=False,
            ).stdout
            match = re.search(r'"IOPlatformUUID"\s*=\s*"([^"]+)"', out)
            if match:
                return match.group(1)
        except Exception:  # noqa: BLE001
            pass

    else:  # linux & friends
        for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            try:
                text = open(path).read().strip()  # noqa: SIM115 — tiny constant files
                if text:
                    return text
            except OSError:
                continue

    return f"{platform.system()}|{platform.node()}|{platform.machine()}"


def device_id() -> str:
    """Stable per-machine id, grouped as MCDEV-XXXX-XXXX-XXXX."""
    override = os.environ.get("MORPHCAST_DEVICE_ID", "").strip()
    if override:
        return normalize_device_id(override)
    digest = hashlib.sha256(machine_uid().encode()).hexdigest()[:16].upper()
    return "MCDEV-" + "-".join(digest[i:i + 4] for i in range(0, 16, 4))


def normalize_device_id(text: str) -> str:
    """Accept either the grouped display form or raw hex; canonicalise."""
    raw = re.sub(r"[^0-9A-Fa-f]", "", text).upper()
    if not raw:
        return ""
    return "MCDEV-" + "-".join(raw[i:i + 4] for i in range(0, len(raw), 4))


def describe_device() -> dict[str, str]:
    return {
        "device_id": device_id(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "hostname": platform.node(),
        "python": platform.python_version(),
    }
