"""Read PICO controllers and turn relative hand motion into DAM commands."""

from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class InputFrame:
    """A tracked SDK sample with rising button edges and normalized axes.

    Attributes:
        hands: Left and right poses in OpenXR, as metre XYZ and XYZW quaternion.
        pressed: Names of controls pressed since the last sample.
        mobile: Normalized forward, yaw and lift commands.
        timestamp_ns: Timestamp supplied by XRoboToolkit.
    """

    hands: np.ndarray
    pressed: set[str]
    mobile: tuple[float, float, float]
    timestamp_ns: int


class Pico:
    """Poll XRoboToolkit and reject missing, invalid or stale pose packets."""

    def __init__(self, config, sdk=None):
        """Initialize the local XRoboToolkit connection.

        Args:
            config: Controller mapping and tracking limits from YAML.
            sdk: Optional SDK object for exercising the input logic without PICO.

        Raises:
            RuntimeError: If the SDK cannot connect to XRoboToolkit PC Service.
        """
        if sdk is None:
            import xrobotoolkit_sdk as sdk

        self.sdk = sdk
        self.config = config
        self.held = set()
        self.timestamp = None
        self.received_at = None
        self.wait_for_release = True
        try:
            sdk.init()
        except Exception as exc:
            raise RuntimeError("XRoboToolkit 初始化失败，请检查本机 PC Service。") from exc

    def poll(self):
        """Read one sample, gating stale motion and suppressing reconnect edges.

        Returns:
            An InputFrame while tracking is fresh, or None while disconnected.
        """
        try:
            timestamp = int(self.sdk.get_time_stamp_ns())
            hands = np.asarray([
                self.sdk.get_left_controller_pose(), self.sdk.get_right_controller_pose()
            ], dtype=float)
            sticks = {
                "left": self.sdk.get_left_axis(),
                "right": self.sdk.get_right_axis(),
            }
            held = {
                button for button in self.config["buttons"].values()
                if getattr(self.sdk, f"get_{button}_button")()
            }
            if min(self.sdk.get_left_grip(), self.sdk.get_right_grip()) >= self.config["grip_threshold"]:
                held.add("takeover")
            for side in ("left", "right"):
                trigger = getattr(self.sdk, f"get_{side}_trigger")()
                if trigger >= self.config["trigger_threshold"]:
                    held.add(f"clamp_{side}")
        except (RuntimeError, TypeError, ValueError, OverflowError):
            self.wait_for_release = True
            return None

        now = monotonic()
        if timestamp <= 0 or hands.shape != (2, 7) or not np.isfinite(hands).all():
            self.wait_for_release = True
            return None
        if np.allclose(hands[0, :3], hands[1, :3], atol=1e-5):
            self.wait_for_release = True
            return None
        norms = np.linalg.norm(hands[:, 3:], axis=1)
        if np.any(norms < 1e-6):
            self.wait_for_release = True
            return None
        if timestamp != self.timestamp:
            self.timestamp = timestamp
            self.received_at = now
        if now - self.received_at > self.config["tracking_timeout_s"]:
            self.wait_for_release = True
            return None

        hands[:, 3:] /= norms[:, None]
        pressed = held - self.held if not self.wait_for_release else set()
        self.held = held
        if self.wait_for_release:
            self.wait_for_release = bool(held)
        mobile = tuple(self._axis(sticks, name) for name in ("forward", "yaw", "lift"))
        return InputFrame(hands, pressed, mobile, timestamp)

    def close(self):
        """Release the local SDK connection."""
        self.sdk.close()

    def _axis(self, sticks, name):
        spec = self.config["axes"][name]
        index = ("x", "y").index(spec["axis"])
        try:
            value = float(sticks[spec["stick"]][index])
        except (IndexError, TypeError, ValueError):
            return 0.0
        if not np.isfinite(value) or abs(value) > 1.0:
            return 0.0
        deadzone = self.config["deadzone"]
        magnitude = max(0.0, abs(value) - deadzone) / (1 - deadzone)
        return float(np.copysign(magnitude, value) * spec["sign"])


class HandTracking:
    """Anchor each controller to the matching tool in DAM base coordinates."""

    def __init__(self, config):
        """Set up relative pose mapping from the configured OpenXR axes.

        Args:
            config: Controller-to-base rotation, scale and tracking jump limit.
        """
        self.axes = Rotation.from_matrix(config["controller_to_base"])
        self.scale = config["position_scale"]
        self.jump = config["max_pose_jump_m"]
        self.anchors = None
        self.previous = None
        self.locked = [False, False]

    @property
    def engaged(self):
        """Return whether the operator has taken control."""
        return self.anchors is not None

    def release(self):
        """Drop tracking anchors and require a new two-grip takeover."""
        self.anchors = None

    def take_over(self, hands, tools):
        """Set both hand anchors from the currently measured tool poses.

        Args:
            hands: Current OpenXR hand poses, XYZ metres and quaternion XYZW.
            tools: Measured tool poses relative to DAM base, same layout.
        """
        self.anchors = [(hand.copy(), tool.copy()) for hand, tool in zip(hands, tools)]
        self.previous = hands[:, :3].copy()
        self.locked = [False, False]

    def toggle_lock(self, side, hand, tool):
        """Toggle one arm and re-anchor it at the measured pose on unlock.

        Args:
            side: 0 for left or 1 for right.
            hand: Current OpenXR controller pose.
            tool: Current tool pose in DAM base coordinates.
        """
        self.locked[side] = not self.locked[side]
        self.anchors[side] = (hand.copy(), tool.copy())
        self.previous[side] = hand[:3]

    def targets(self, hands):
        """Map relative controller motions into base-relative tool targets.

        Args:
            hands: Left and right OpenXR controller poses for this sample.

        Returns:
            Two poses in the DAM base, with None for each locked arm. Returns
            None for the full pair if tracking jumped and must be re-anchored.
        """
        if np.any(np.linalg.norm(hands[:, :3] - self.previous, axis=1) > self.jump):
            self.release()
            return None
        self.previous[:] = hands[:, :3]
        targets = []
        for locked, hand, (hand_start, tool_start) in zip(self.locked, hands, self.anchors):
            if locked:
                targets.append(None)
                continue
            position = tool_start[:3] + self.axes.apply(hand[:3] - hand_start[:3]) * self.scale
            delta = Rotation.from_quat(hand[3:]) * Rotation.from_quat(hand_start[3:]).inv()
            rotation = self.axes * delta * self.axes.inv() * Rotation.from_quat(tool_start[3:])
            targets.append(np.r_[position, rotation.as_quat()])
        return targets
