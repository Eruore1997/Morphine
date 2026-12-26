"""Command-line entry point. Default (no args) opens the desktop GUI.

Headless smoke test (no camera, no GPU, no Qt):
    python -m morphcast --dry-run --frames 60

Headless real run with lip guard + reference image:
    python -m morphcast --headless --source webcam --engine rival-rt \
        --look neon-ronin --reference me-target.jpg --output virtualcam

Pick a microphone for audio-driven lip sync (any device on the machine):
    python -m morphcast --list-mics
    python -m morphcast --headless --source webcam --audio-lipsync --mic "usb headset"
    python -m morphcast --headless --source webcam --audio-lipsync --mic-device 2

List cameras and pick one (device names from DirectShow on Windows):
    python -m morphcast --list-cameras
    python -m morphcast --headless --source webcam --camera 1

OBS over network (cloud GPU box):
    python -m morphcast --headless --source webcam --output mjpeg --mjpeg-port 8081

Cloud GPU box runs the model, this machine keeps camera + output:
    python -m morphcast.cloud_worker --engine rival-rt --token SECRET     # on the GPU box
    python -m morphcast --headless --engine rival-rt --compute cloud \
        --cloud-endpoint http://box-ip:8090 --cloud-token SECRET --output virtualcam

"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .config import EngineConfig, PipelineConfig, looks_table
from .engines import ENGINE_INFO, LightweightEngine, build_engine
from .gpu_route import check_token, local_gpu_info, resolve
from .latency import LatencyMonitor
from .licensing import LicenseGate, LicenseStatus, build_default_gate
from .lipsync import LipSyncGuard
from .output import build_output
from .stages import FnStage, Frame, Pipeline
from .capture import SyntheticSource

GATE_RECHECK_S = 30.0      # re-evaluate the license this often while running
LATENCY_PRINT_S = 5.0      # console latency line cadence


def run_headless(args: argparse.Namespace, cfg: PipelineConfig, gate: LicenseGate) -> int:
    if args.source == "synthetic" or args.dry_run:
        source = SyntheticSource(cfg.engine.width, cfg.engine.height, cfg.engine.fps)
    else:
        from .capture import WebcamSource

        if args.source.startswith("url:"):
            source = WebcamSource(args.source[4:], cfg.engine.width, cfg.engine.height, cfg.engine.fps)
        else:
            source = WebcamSource(cfg.camera_index, cfg.engine.width, cfg.engine.height, cfg.engine.fps)

    if args.engine == "lightweight" or args.dry_run:
        engine = LightweightEngine(cfg.engine.width, cfg.engine.height)
    else:
        # where does the transform run? (auto: the cloud box wins only when it
        # beats the local card, or when this machine has no GPU at all)
        decision = resolve(cfg)
        print(f"[morphcast] {decision.reason}")
        if decision.target == "cloud":
            from dataclasses import asdict

            from .engines.remote import RemoteEngine

            engine = RemoteEngine(
                endpoint=cfg.cloud.endpoint, token=cfg.cloud.token,
                worker_engine=args.worker_engine or args.engine,
                engine_params={k: v for k, v in asdict(cfg.engine).items() if k != "engine"},
                width=cfg.engine.width, height=cfg.engine.height,
                timeout_s=cfg.cloud.timeout_s, load_timeout_s=cfg.cloud.load_timeout_s,
                jpeg_quality=cfg.cloud.jpeg_quality)
            engine.load()
        else:
            engine = build_engine(args.engine, cfg.engine)
            engine.load()

    # reference image ("make me look like THIS")
    if args.reference:
        from .reference import load_reference

        ref = load_reference(args.reference, cfg.engine.width, cfg.engine.height)
        if ref is None:
            print(f"[morphcast] reference image not found: {args.reference}")
        elif getattr(engine, "supports_reference", False):
            engine.set_reference(ref)
            print(f"[morphcast] reference image active ({ref.shape[1]}x{ref.shape[0]})")
        else:
            print(f"[morphcast] engine '{args.engine}' ignores reference images — "
                  f"switch to lightweight or qwen-edit to use one")

    # lip-sync guard (default on): keeps your lips/eyes in the output
    guard = None
    if cfg.lip_sync and not args.no_lipsync:
        guard = LipSyncGuard(cfg.engine.width, cfg.engine.height,
                             preserve_eyes=cfg.preserve_eyes, enabled=True)
        print("[morphcast] lip-sync guard ON (mouth + eyes preserved)")

    # audio-driven lip sync: capture from the user's chosen microphone
    audio = None
    if cfg.mic.enabled and not args.no_lipsync:
        from .lipsync import AudioLipSync

        # resolve_microphone contract: int = device index, str = name fragment,
        # None = system default — matches MicConfig exactly.
        selector = cfg.mic.device if cfg.mic.device >= 0 else (cfg.mic.name or None)
        audio = AudioLipSync(
            selector=selector,
            samplerate=cfg.mic.samplerate, block_ms=cfg.mic.block_ms, gate=cfg.mic.gate,
        )
        try:
            audio.start()
            print(f"[morphcast] mic: {audio.label} (audio-driven lip sync ON)")
        except RuntimeError as exc:
            print(f"[morphcast] mic unavailable: {exc}")
            audio = None

    output = build_output("frames" if args.dry_run else (args.output or cfg.output.target), {
        "frames_dir": cfg.output.frames_dir,
        "max_frames": args.frames,
        "virtualcam_device": cfg.output.virtualcam_device,
        "fps": cfg.output.fps,
        "mjpeg_port": cfg.output.mjpeg_port,
    })

    pipeline = Pipeline()
    pipeline.add(FnStage("capture", lambda f, c: f))
    if audio is not None:
        def _mic_stage(frame: Frame, ctx: dict) -> Frame:
            state = audio.poll()
            if state is not None:
                frame.meta["mouth_state"] = state
            return frame

        pipeline.add(FnStage("mic", _mic_stage))
    pipeline.add(FnStage("transform", lambda f, c: engine.transform(f, c["look"])))
    if guard is not None:
        pipeline.add(FnStage("lip-guard", lambda f, c: guard.process(f, c["original"])))
    pipeline.add(FnStage("output", lambda f, c: (output.write(f), f)[1]))
    pipeline.ctx["look"] = args.look

    print(f"[morphcast] engine={args.engine} look={args.look} "
          f"source={'synthetic' if args.dry_run else args.source} — Ctrl+C to stop")

    # ── latency calculator + license re-check loop ───────────────────────
    monitor = LatencyMonitor()
    frames_iter = source.frames()
    start = time.time()
    processed = 0
    fps_frames = 0
    fps_window = start
    fps = 0.0
    last_gate = start
    last_print = start
    locked: LicenseStatus | None = None
    try:
        while True:
            monitor.start_frame()
            t_grab = time.perf_counter()
            frame = next(frames_iter)
            capture_ms = (time.perf_counter() - t_grab) * 1000.0
            ts = frame.meta.get("ts")
            monitor.note_camera_input(capture_ms,
                                      (time.time() - ts) * 1000.0 if ts else None)

            if audio is not None:
                monitor.note_audio_input(age_ms=audio.audio_age_ms,
                                         buffer_ms=audio.buffered_ms)

            if frame.matte is None:
                from .segmentation import PersonMatte

                frame = PersonMatte(cfg.engine.width, cfg.engine.height)(frame, processed * 33)
            pipeline.ctx["original"] = frame

            with monitor.stage("pipeline"):
                out, _ = pipeline.run(frame)

            processed += 1
            fps_frames += 1
            now = time.time()
            if now - fps_window >= 1.0:
                fps = fps_frames / (now - fps_window)
                fps_frames, fps_window = 0, now
            monitor.finish_frame(fps)

            if now - last_print >= LATENCY_PRINT_S:
                last_print = now
                print(f"[morphcast] {monitor.summary_line()}")

            # license time-lock: re-check while running, stop the whole app on expiry
            if now - last_gate >= GATE_RECHECK_S:
                last_gate = now
                gate_status = gate.evaluate()
                if not gate_status.active:
                    locked = gate_status
                    break

            if args.dry_run and processed >= args.frames:
                break
            if args.max_seconds and now - start > args.max_seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if audio is not None:
            audio.stop()
        if hasattr(output, "close"):
            output.close()

    print(f"[morphcast] {processed} frames · {pipeline.summary()}")
    print(monitor.report_text())
    if args.latency_csv:
        rows = monitor.write_csv(args.latency_csv)
        print(f"[morphcast] latency rows written: {rows} → {args.latency_csv}")
    if locked is not None:
        print(f"[morphcast] LICENSE LOCKED: {locked.reason} — {locked.detail}")
        print("[morphcast] activate a new key with:  python -m morphcast --activate <KEY>")
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="morphcast",
        description="Local real-time persona pipeline — webcam in, transformed camera out. No accounts, no APIs.",
    )
    parser.add_argument("--config", default=None, help="JSON config file")
    parser.add_argument("--headless", action="store_true", help="run without the desktop GUI")
    parser.add_argument("--source", default="webcam",
                        help="webcam | synthetic | url:http://host/stream.mjpeg (network camera, rtsp also works)")
    parser.add_argument("--engine", default=None, choices=list(ENGINE_INFO),
                        help="model to run (default from config: lightweight)")
    parser.add_argument("--look", default=None, help="preset look id (see --list-looks) or free instruction text")
    parser.add_argument("--output", default=None, choices=["preview", "virtualcam", "frames", "mjpeg"])
    parser.add_argument("--quantization", default=None, choices=["none", "fp8", "gguf"])
    parser.add_argument("--low-vram", action="store_true", help="diffusers CPU offload for 8-12 GB cards")
    parser.add_argument("--reference", default=None, metavar="PATH",
                        help="reference image (character/outfit/scene) to condition the look")
    parser.add_argument("--no-lipsync", action="store_true",
                        help="disable the lip-sync guard (your lips are kept by default)")
    parser.add_argument("--no-eye-guard", action="store_true", help="lip guard: keep only the mouth")
    parser.add_argument("--audio-lipsync", action="store_true",
                        help="capture mic audio for audio-driven lip sync (per-frame mouth state + MuseTalk feed)")
    parser.add_argument("--mic", default=None, metavar="NAME",
                        help='microphone by name fragment, e.g. --mic "usb headset" (see --list-mics)')
    parser.add_argument("--mic-device", type=int, default=None, metavar="INDEX",
                        help="microphone by device index (see --list-mics)")
    parser.add_argument("--list-mics", action="store_true",
                        help="list every microphone on this machine and exit")
    parser.add_argument("--list-cameras", action="store_true",
                        help="list every camera on this machine (index + device name) and exit")
    parser.add_argument("--camera", type=int, default=None, metavar="INDEX",
                        help="camera index to capture from (see --list-cameras)")
    parser.add_argument("--models-status", action="store_true",
                        help="show which model weights are on disk (sizes, partial "
                             "downloads, cache location), then exit")
    parser.add_argument("--compute", default=None, choices=["auto", "local", "cloud"],
                        help="where the transform runs: auto picks the stronger GPU "
                             "(default), local = this computer, cloud = the GPU box")
    parser.add_argument("--cloud-endpoint", default=None, metavar="URL",
                        help="cloud worker base URL, e.g. http://box-ip:8090")
    parser.add_argument("--cloud-token", default=None, metavar="SECRET",
                        help="shared secret of the cloud worker (same --token as the worker)")
    parser.add_argument("--worker-engine", default=None, choices=list(ENGINE_INFO),
                        help="engine to run on the cloud box (default: same as --engine)")
    parser.add_argument("--cloud-status", action="store_true",
                        help="probe the local GPU + the cloud worker and print who would "
                             "run the transform, then exit")
    parser.add_argument("--activate", default=None, metavar="KEY",
                        help="activate a license key (MC1.…); the app locks when no valid license is present")
    parser.add_argument("--license-status", action="store_true",
                        help="show license state, time left and this device id, then exit")
    parser.add_argument("--export-audit", default=None, metavar="PATH",
                        help="write the license usage trail (heartbeats) to a JSON file for the issuer")
    parser.add_argument("--latency-csv", default=None, metavar="PATH",
                        help="write the per-frame latency table (camera/audio/e2e) to CSV at the end of the run")
    parser.add_argument("--mjpeg-port", type=int, default=None,
                        help="port for the MJPEG stream output (OBS network source)")
    parser.add_argument("--dry-run", action="store_true", help="CPU-only: synthetic frames, lightweight engine")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--max-seconds", type=float, default=0)
    parser.add_argument("--list-engines", action="store_true")
    parser.add_argument("--list-looks", action="store_true")
    args = parser.parse_args(argv)

    if args.list_engines:
        for engine_id, info in ENGINE_INFO.items():
            print(f"\n{engine_id} — {info.label}")
            print(f"  VRAM:   {info.vram}")
            print(f"  Speed:  {info.speed}")
            print(f"  License:{info.license}")
            print(f"  {info.note}")
        return 0
    if args.list_mics:
        from .lipsync import list_microphones

        try:
            mics = list_microphones()
        except RuntimeError as exc:
            print(exc)
            return 1
        if not mics:
            print("no input devices found — check OS privacy settings and cable")
            return 1
        print("microphones available for lip-sync audio input:")
        for mic in mics:
            mark = "  (system default)" if mic["default"] else ""
            print(f"  [{mic['index']:>3}] {mic['name']}")
            print(f"       {mic['hostapi']} · {mic['channels']} ch · {mic['samplerate']} Hz{mark}")
        print("\npick one with: --mic-device <index>   or   --mic \"<name fragment>\"")
        return 0
    if args.list_cameras:
        from .capture import camera_devices, is_virtual_camera

        devices = camera_devices()
        if not devices:
            print("no cameras detected — check the cable, OS privacy settings, and")
            print("whether another app (Zoom / OBS / Teams) is holding the camera")
            return 1
        print("cameras actively available on this machine:")
        for index, name in devices:
            tag = "  [virtual]" if is_virtual_camera(name) else ""
            print(f"  [{index}] {name}{tag}")
        physical = [f"--camera {i}" for i, n in devices if not is_virtual_camera(n)]
        if physical:
            print("\nhardware cameras (recommended): " + "  or  ".join(physical))
        else:
            print("\nonly virtual cameras answered — pick one with --camera <index>,")
            print("or in the GUI SOURCE panel")
        return 0
    if args.list_looks:
        for look_id, look in looks_table().items():
            print(f"\n{look_id} ({look['kind']}):\n  {look['instruction']}")
        return 0
    if args.models_status:
        import importlib.util

        script = Path(__file__).resolve().parent.parent / "scripts" / "download_models.py"
        if not script.exists():
            print(f"[morphcast] downloader script missing: {script}")
            return 1
        spec = importlib.util.spec_from_file_location("morphcast_download_models", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        code = mod.cmd_status()
        if code != 0:
            print("[morphcast] missing weights only matter for the diffusion "
                  "engines — the Lightweight baseline runs without any heavy "
                  "model. The small selfie_segmenter tflite adds background "
                  "swap on top of it (setup.bat fetches it automatically).")
        return code

    if args.cloud_status:
        cfg = PipelineConfig.load(args.config)
        if args.cloud_endpoint:
            cfg.cloud.endpoint = args.cloud_endpoint
        if args.cloud_token:
            cfg.cloud.token = args.cloud_token
        local = local_gpu_info()
        print(f"local gpu    : {local.describe() if local else 'none (CPU only)'}")
        if not cfg.cloud.endpoint:
            print("cloud worker: (no endpoint configured — set --cloud-endpoint or the "
                  "CLOUD GPU panel; the box runs  python -m morphcast.cloud_worker)")
        else:
            ok, message = check_token(cfg.cloud.endpoint, cfg.cloud.token,
                                      cfg.cloud.probe_timeout_s)
            print(f"cloud worker : {'UP ' if ok else 'DOWN'} — {cfg.cloud.endpoint}")
            print(f"               {message}")
        decision = resolve(cfg)
        print(f"\n{decision.reason}")
        return 0

    # ── license gate: activation, status, audit export ───────────────────
    gate = build_default_gate()
    if args.activate:
        status = gate.activate(args.activate)
        if status.active:
            print(f"[morphcast] license {status.license_id} activated ({status.tier}) · "
                  f"{status.remaining_text()} · bound to {status.device_id}")
            return 0
        print(f"[morphcast] activation failed [{status.reason}]: {status.detail}")
        return 3
    if args.license_status:
        status = gate.evaluate()
        print(f"device id    : {status.device_id}")
        if status.state == "active":
            print(f"license      : {status.license_id} ({status.tier}) · {status.remaining_text()} · "
                  f"{status.bound}-bound · expires "
                  f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(status.expires_at))}")
            print("usage trail  : python -m morphcast --export-audit audit.json")
            return 0
        print(f"state        : LOCKED [{status.reason}] — {status.detail}")
        if status.reason == "not_configured":
            print("fix          : python issuer/licensectl.py keygen   (owner machine only)")
        elif status.reason == "missing":
            print("fix          : paste the key you received with --activate <KEY> (or the LICENSE panel)")
        return 3
    if args.export_audit:
        path = gate.export_audit(args.export_audit)
        print(f"[morphcast] usage trail written: {path}")
        return 0

    cfg = PipelineConfig.load(args.config)
    if args.engine:
        cfg.engine.engine = args.engine
    if args.look:
        cfg_look = args.look
    else:
        cfg_look = "original"
    if args.quantization:
        cfg.engine.quantization = args.quantization
    if args.low_vram:
        cfg.engine.low_vram = True
    if args.output:
        cfg.output.target = args.output
    if args.mjpeg_port:
        cfg.output.mjpeg_port = args.mjpeg_port
    if args.no_lipsync:
        cfg.lip_sync = False
    if args.no_eye_guard:
        cfg.preserve_eyes = False
    if args.audio_lipsync:
        cfg.mic.enabled = True
    if args.mic is not None:
        cfg.mic.enabled = True
        cfg.mic.name = args.mic
        cfg.mic.device = -1          # name takes precedence
    if args.mic_device is not None:
        cfg.mic.enabled = True
        cfg.mic.device = args.mic_device
        cfg.mic.name = ""
    if args.reference:
        cfg.reference_image = args.reference
    if args.camera is not None:
        cfg.camera_index = args.camera
    if args.compute:
        cfg.cloud.compute = args.compute
    if args.cloud_endpoint:
        cfg.cloud.endpoint = args.cloud_endpoint
    if args.cloud_token:
        cfg.cloud.token = args.cloud_token

    if not args.headless and not args.dry_run:
        from .gui import run_gui

        return run_gui(cfg, initial_look=cfg_look, gate=gate)

    # headless runs still need a live license — the whole app locks otherwise
    status = gate.evaluate()
    if not status.active:
        print(f"[morphcast] LICENSE LOCKED [{status.reason}]: {status.detail}")
        print(f"[morphcast] this device: {status.device_id} — send it to the issuer for a bound key")
        print("[morphcast] activate:  python -m morphcast --activate <KEY>")
        return 3

    return run_headless(args, cfg, gate)


if __name__ == "__main__":
    raise SystemExit(main())
