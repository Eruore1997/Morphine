"""Virtual camera plumbing: status probe, backend selection, output adapter.

Runs on machines with no camera driver at all — the contract is that
everything degrades to clean, actionable errors instead of crashing.
"""

from __future__ import annotations

import morphcast.output as output_mod
from morphcast.output import (MORPHCAST_CAMERA_NAME, VirtualCamOutput, build_output,
                              candidate_backends, vcam_status)


def test_camera_name_branding():
    assert MORPHCAST_CAMERA_NAME == "Morphcast Camera"
    assert "Morphcast Camera" in output_mod.MORPHCAST_CAMERA_NAME


def test_status_shape_without_drivers():
    s = vcam_status()
    assert isinstance(s, dict)
    for key in ("pyvirtualcam", "drivers", "ready", "camera_name", "hint"):
        assert key in s
    if not s["drivers"]:
        # no driver → not ready, and the hint tells the user what to run
        assert s["ready"] is False
        assert "setup_camera.py" in s["hint"]
        assert s["camera_name"] == MORPHCAST_CAMERA_NAME


def test_candidates_per_platform():
    import sys

    cands = candidate_backends()
    if sys.platform == "win32":
        assert cands == ("unity", "obs")
    else:
        assert "v4l2loopback" in cands


def test_open_without_driver_is_actionable():
    s = vcam_status()
    out = VirtualCamOutput()
    if s["ready"]:
        out.open(320, 240)          # driver really present: must succeed
        out.close()
        return
    try:
        out.open(320, 240)
    except RuntimeError as exc:
        assert "setup_camera.py" in str(exc)
    except ImportError:
        pass                        # pyvirtualcam itself missing — also fine
    else:
        raise AssertionError("open() succeeded with no driver installed")


def test_build_output_returns_vcam():
    out = build_output("virtualcam", {"fps": 30})
    assert isinstance(out, VirtualCamOutput)
    assert out.device == MORPHCAST_CAMERA_NAME
    assert out.camera_name == ""    # only known after open()


def test_close_is_idempotent():
    out = VirtualCamOutput()
    out.close()                     # no camera yet — must not raise
    out.close()
