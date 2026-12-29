"""Entry point — installs the crash log before anything else can die silently.

v1.9.2 field report: the terminal "closed while loading" — the app vanished
mid engine-load with no traceback. Native crashes (access violations inside
torch/Qt) and slot exceptions print nothing useful by default, so every run
now appends to <app folder>/morphcast.log:

- faulthandler catches the hard native exits and writes the Python stack;
- sys.excepthook + threading.excepthook copy unhandled tracebacks there;
- each run starts with a header line (version, time, Python) so screenshots
  and the log stay matched up.

The terminal stays exactly as it was — this only ADDS the log file.
"""

from __future__ import annotations

import faulthandler
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent / "morphcast.log"


def install_crash_log() -> None:
    """Never raises: a read-only folder simply means no log, as before."""
    try:
        handle = LOG_PATH.open("a", buffering=1, encoding="utf-8", errors="replace")
    except OSError:
        return
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    python = sys.version.split()[0]
    handle.write(f"\n===== morphcast | {stamp} | Python {python} =====\n")
    faulthandler.enable(handle)  # native crashes (torch/Qt) land in the log

    def _hook(tp, value, tb) -> None:
        traceback.print_exception(tp, value, tb)
        try:
            print(f"\n[fatal] traceback also written to {LOG_PATH}", file=sys.stderr)
            traceback.print_exception(tp, value, tb, file=handle)
        except Exception:  # noqa: BLE001 — logging must never raise
            pass

    sys.excepthook = _hook

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        _hook(args.exc_type, args.exc_value, args.exc_traceback)

    threading.excepthook = _thread_hook


install_crash_log()

from .cli import main  # noqa: E402  (imported after the crash log, on purpose)

if __name__ == "__main__":
    raise SystemExit(main())
