"""Run the PICO workcell recorder in one Isaac Sim process."""

import argparse
from contextlib import ExitStack
import logging
from pathlib import Path
import signal
from time import monotonic, sleep

import numpy as np
import yaml

from .vr import HandTracking, Pico


LOG = logging.getLogger("teleop")
_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "teleop.yaml"


def load_config(path):
    """Load YAML and resolve paths relative to the selected file.

    Args:
        path: Configuration file path.

    Returns:
        Settings with resolved USD and output paths.

    Raises:
        ValueError: If rates, tracking mapping or camera layout are invalid.
        FileNotFoundError: If the configured scene cannot be found.
    """
    path = Path(path).expanduser().resolve()
    config = yaml.safe_load(path.read_text())
    scene = config["scene"]
    scene["usd"] = str((path.parent / scene["usd"]).resolve(strict=True))
    recording = config["recording"]
    recording["output_dir"] = str((path.parent / Path(recording["output_dir"]).expanduser()).resolve())
    rates = config["simulation"]
    physics, control, capture = (rates[key] for key in ("physics_hz", "control_hz", "capture_hz"))
    if any(type(hz) is not int or hz <= 0 for hz in (physics, control, capture)):
        raise ValueError("Simulation rates must be positive integer Hz")
    if physics % control or physics % capture:
        raise ValueError("control_hz and capture_hz must divide physics_hz")
    limits = config["vr"]
    if not 0 <= limits["deadzone"] < 1 or limits["tracking_timeout_s"] <= 0:
        raise ValueError("Invalid VR deadzone or tracking timeout")
    axes = np.asarray(limits["controller_to_base"], dtype=float)
    if axes.shape != (3, 3) or not np.allclose(axes @ axes.T, np.eye(3)) or not np.isclose(np.linalg.det(axes), 1):
        raise ValueError("controller_to_base must be a 3×3 rotation matrix")
    buttons = list(limits["buttons"].values())
    if set(buttons) != {"A", "B", "X", "Y"} or len(buttons) != 4:
        raise ValueError("Assign each of A, B, X, Y to a single button action")
    cameras = config["cameras"]
    if set(cameras) != {"cam_high", "cam_left_wrist", "cam_right_wrist"}:
        raise ValueError("Configure the head and both wrist cameras")
    config["cameras"] = cameras = {
        key: spec for key, spec in cameras.items() if spec.get("enabled", True)
    }
    if not cameras:
        raise ValueError("Enable at least one camera")
    if len({spec["topic"] for spec in cameras.values()}) != len(cameras):
        raise ValueError("Each camera needs a distinct MCAP topic")
    for key, spec in cameras.items():
        if len(spec["resolution"]) != 2 or any(type(n) is not int or n <= 0 for n in spec["resolution"]):
            raise ValueError(f"{key} resolution must contain positive integer width and height")
    if not 1 <= recording["jpeg_quality"] <= 100 or recording["min_frames"] < 1:
        raise ValueError("Invalid JPEG quality or minimum episode length")
    return config


def _run_workcell(config, smoke_frames):
    from .recorder import Recorder
    from .simulation import Workcell

    sim = config["simulation"]
    control_stride = sim["physics_hz"] // sim["control_hz"]
    capture_stride = sim["physics_hz"] // sim["capture_hz"]
    buttons = config["vr"]["buttons"]
    stop_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    with ExitStack() as resources:
        # Signals can arrive while a Kit or USD native callback is active.
        # Stop at the next loop boundary so those callbacks can finish.
        for signum in (signal.SIGINT, signal.SIGTERM):
            resources.callback(signal.signal, signum, signal.getsignal(signum))
            signal.signal(signum, request_stop)
        workcell = resources.enter_context(Workcell(config))
        pico = None if smoke_frames else Pico(config["vr"])
        if pico:
            resources.callback(pico.close)
        recorder = Recorder(config)
        resources.callback(recorder.cancel)
        tracking = HandTracking(config["vr"])
        LOG.info("场景与 %d 路相机已加载", len(config["cameras"]))
        if smoke_frames:
            recorder.start(workcell.generation)
        else:
            LOG.info("等待 PICO 跟踪，松开按键后同时按下双 Grip 接管")
        tracked = False
        deadline = monotonic()

        while not stop_requested and workcell.app.is_running():
            if pico and workcell.frame_step % control_stride == 0:
                frame = pico.poll()
                if frame is None and tracked:
                    LOG.info("PICO 跟踪丢失，底盘停止，录制暂停")
                if frame is not None and not tracked:
                    LOG.info("收到 PICO 双手位姿")
                tracked = frame is not None
                if frame is None and tracking.engaged:
                    workcell.hold()
                    tracking.release()
                    recorder.pause()
                elif frame is not None:
                    reset = _apply_input(frame, tracking, workcell, recorder, buttons)
                    if reset:
                        deadline = monotonic()

            workcell.step()
            if workcell.frame_step % capture_stride == 0:
                images = workcell.capture()
                if recorder.active and (smoke_frames or tracking.engaged and not any(tracking.locked)):
                    recorder.write(workcell.snapshot(), images)
                    if smoke_frames and recorder.frames == smoke_frames:
                        for name, image in images.items():
                            if image.min() == image.max():
                                raise RuntimeError(f"Camera {name} returned a uniform RGB frame")
                        saved = recorder.save(success=False)
                        if not saved:
                            raise RuntimeError("Smoke recording unexpectedly had no frames")
                        LOG.info("相机和 MCAP 验证完成，%d 帧 %s", smoke_frames, saved)
                        return
            if sim["realtime"] and not smoke_frames:
                deadline = max(deadline + workcell.dt, monotonic())
                sleep(max(0, deadline - monotonic()))

        if smoke_frames:
            raise RuntimeError("Isaac Sim closed before the smoke recording completed")
        LOG.info("采集已退出")


def _apply_input(frame, tracking, world, recorder, buttons):
    pressed = frame.pressed
    if "takeover" in pressed:
        tracking.take_over(frame.hands, world.tools())
        LOG.info("双手已标定，遥操接管")
    if not tracking.engaged:
        return False

    if buttons["record"] in pressed:
        if recorder.active:
            recorder.cancel()
            world.reset()
            tracking.release()
            LOG.info("回合已取消，场景已复位")
            return True
        if not any(tracking.locked):
            recorder.start(world.generation)
            LOG.info("MCAP 回合开始录制")
    elif buttons["save"] in pressed and recorder.active:
        saved = recorder.save()
        if saved:
            LOG.info("回合已保存 %s", saved)
        else:
            LOG.info("回合短于最少帧数，已取消")
        world.reset()
        tracking.release()
        return True

    for index, side in enumerate(("left", "right")):
        if buttons[f"lock_{side}"] in pressed:
            tracking.toggle_lock(index, frame.hands[index], world.tools()[index])
            world.hold(index)
            LOG.info("%s臂%s", "左" if side == "left" else "右", "锁定" if tracking.locked[index] else "解锁")
        if not tracking.locked[index] and f"clamp_{side}" in pressed:
            world.toggle_clamp(index)
    if any(tracking.locked):
        recorder.pause()

    targets = tracking.targets(frame.hands)
    if targets is None:
        world.hold()
        recorder.pause()
        LOG.info("手柄位姿突变，请重新按双 Grip 标定")
    else:
        world.command(targets, frame.mobile)
    return False


def _probe_pico(config):
    """Wait briefly for fresh tracking without opening Isaac Sim."""
    pico = Pico(config)
    try:
        deadline = monotonic() + 5.0
        timestamps = set()
        while monotonic() < deadline:
            if (frame := pico.poll()) is not None:
                timestamps.add(frame.timestamp_ns)
                if len(timestamps) >= 2:
                    LOG.info("PICO 左右手柄均在发送实时位姿")
                    return
            sleep(0.025)
        raise RuntimeError("SDK 已初始化，5 秒内没有收到持续更新的双手位姿")
    finally:
        pico.close()


def main():
    """Run the command-line entry point and report initialization failures.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--headless", action="store_true", help="Run without an Isaac Sim window")
    parser.add_argument("--output", type=Path, help="Override recording output directory")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke-frames", type=int, help="Record N frames from enabled cameras headless without PICO")
    modes.add_argument("--probe-pico", action="store_true", help="Check PICO tracking without opening Isaac Sim")
    args = parser.parse_args()
    if args.smoke_frames is not None and args.smoke_frames < 1:
        parser.error("--smoke-frames requires a positive frame count")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        config = load_config(args.config)
        if args.headless or args.smoke_frames:
            config["simulation"]["headless"] = True
        if args.output:
            config["recording"]["output_dir"] = str(args.output.expanduser().resolve())
        if args.probe_pico:
            _probe_pico(config["vr"])
        else:
            if args.smoke_frames:
                config["recording"]["min_frames"] = 1
            _run_workcell(config, args.smoke_frames)
    except KeyboardInterrupt:
        LOG.info("采集已退出")
        return 0
    except (OSError, ImportError, RuntimeError, ValueError, KeyError) as exc:
        LOG.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
