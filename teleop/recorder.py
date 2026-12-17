"""Write synchronized RGB, robot actions and observations to ROS 2 MCAP."""

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil
import tempfile
from time import time_ns

import cv2
from mcap.writer import Writer
import numpy as np
from rosbags.typesys import Stores, get_typestore
import yaml


_TIMING_FIELDS = ("generation", "step", "simulation_ns", "command_sequence", "wall_ns")


class Recorder:
    """Commit complete episodes and keep unfinished files out of the manifest."""

    def __init__(self, config):
        """Configure the writer without creating an empty recording session.

        Args:
            config: Session settings, camera topics and output destination.
        """
        self.config = config
        self.store = get_typestore(Stores.ROS2_FOXY)
        self.session = None
        self.episode = None
        self.completed = []

    @property
    def active(self):
        """Return whether an episode is currently open for frames."""
        return self.episode is not None

    def start(self, generation):
        """Start an empty episode in a temporary directory.

        Args:
            generation: The current physics reset generation.

        Raises:
            RuntimeError: If an episode is already open.
        """
        if self.active:
            raise RuntimeError("An episode is already recording")
        if self.session is None:
            root = Path(self.config["recording"]["output_dir"])
            root.mkdir(parents=True, exist_ok=True)
            prefix = datetime.now().strftime("%Y%m%d-%H%M%S") + "-"
            self.session = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
        name = f"episode_{len(self.completed):06d}"
        work = self.session / f".{name}.partial"
        work.mkdir()
        self.episode = work
        self.name = name
        self.file = None
        self.frames = 0
        self.generation = generation
        self.segment_starts = [0]
        self.paused = False
        self.last_ns = 0
        self.last_step = None
        self.channels = {}
        self.schemas = {}
        self.counts = Counter()
        try:
            self.file = (work / f"{name}_0.mcap").open("wb")
            self.writer = Writer(self.file, enable_data_crcs=True)
            self.writer.start(profile="ros2", library="NiDec_VLA")
        except BaseException:
            self.cancel()
            raise

    def pause(self):
        """Mark a deliberate gap before the next recorded frame."""
        if self.active:
            self.paused = True

    def write(self, state, images):
        """Serialize one physics step with all enabled RGB cameras and actions.

        Args:
            state: Workcell snapshot from the step used to render the images.
            images: RGB arrays keyed by the camera names in YAML.

        Raises:
            ValueError: If the generation, frame stride or camera set is wrong.
        """
        cameras = self.config["cameras"]
        if not self.active or self.generation != state["generation"]:
            raise ValueError("Cannot record across a simulation reset")
        if images.keys() != cameras.keys():
            raise ValueError("Synchronized capture requires all configured cameras")
        step = state["step"]
        rates = self.config["simulation"]
        stride = rates["physics_hz"] // rates["capture_hz"]
        if self.last_step is not None:
            gap = step - self.last_step
            if gap <= 0 or gap % stride or (gap != stride and not self.paused):
                raise ValueError(f"Unexpected capture step gap: {self.last_step} to {step}")
            if gap != stride:
                self.segment_starts.append(self.frames)

        # The MCAP log/header share a timestamp. The timing topic carries the
        # deterministic physics time, independent of render/encoding speed.
        stamp = max(time_ns(), self.last_ns + 1)
        if not self.frames:
            self.first_ns = stamp
            self.first_sim_ns = state["simulation_ns"]
            self.metadata = {
                "schema": "nidec.transfer.ros2.v1",
                "robot_type": "DAM_Tron2A",
                "scene": Path(self.config["scene"]["usd"]).stem,
                "nominal_fps": rates["capture_hz"],
                "camera_image_hw": {key: list(value.shape[:2]) for key, value in images.items()},
                "cameras": list(cameras),
                "camera_topics": {key: spec["topic"] for key, spec in cameras.items()},
                "timing_topic": "/embodi/frame_timing",
                "timing_fields": list(_TIMING_FIELDS),
                "joint_names": state["joint_names"],
                "gripper_semantics": "/gripper_* uses percent open; /clamp/* uses metres of travel",
                "object_pose_topics": {state["payload_path"]: self._payload_topic(state["payload_path"])},
                "drop_slot": {"prim": state["drop_path"], "world_pose_xyzw": state["drop_pose"]},
                "ee_frame": "base_link",
                "units": "metres, radians, seconds, quaternion XYZW",
            }
            self.writer.add_metadata("episode", {key: json.dumps(value) for key, value in self.metadata.items()})

        messages = list(self._state_messages(state, stamp))
        for camera, rgb in images.items():
            height, width = rgb.shape[:2]
            if [width, height] != cameras[camera]["resolution"]:
                raise ValueError(f"{camera} rendered {width}×{height}, check its configured resolution")
            jpeg_quality = self.config["recording"]["jpeg_quality"]
            ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [
                cv2.IMWRITE_JPEG_QUALITY, jpeg_quality,
            ])
            if not ok:
                raise RuntimeError(f"Failed to encode JPEG for {camera}")
            messages.append((cameras[camera]["topic"], self._type(
                "sensor_msgs/msg/CompressedImage", self._header(stamp, camera),
                "rgb8; jpeg compressed bgr8", jpeg.ravel(),
            )))
        for topic, message in messages:
            self._write_message(topic, message, stamp)
        self.paused = False
        self.last_step = step
        self.last_ns = stamp
        self.last_sim_ns = state["simulation_ns"]
        self.frames += 1

    def save(self, *, success=True):
        """Finish and commit an episode with enough frames.

        Args:
            success: Whether the operator marked a successful task.

        Returns:
            Path to the MCAP, or None when the clip was too short.
        """
        if not self.active:
            return None
        if self.frames < self.config["recording"]["min_frames"]:
            self.cancel()
            return None

        final = self.session / self.name
        filename = f"{self.name}_0.mcap"
        work = self.episode
        try:
            self.writer.finish()
            self.file.close()
            self._write_sidecars(work, filename)
            work.rename(final)
            entry = {
                "file": f"{self.name}/{filename}",
                "frames": self.frames,
                "segment_start_frames": self.segment_starts,
                "first_timestamp_ns": self.first_ns,
                "last_timestamp_ns": self.last_ns,
                "first_simulation_ns": self.first_sim_ns,
                "last_simulation_ns": self.last_sim_ns,
                "success": success,
            }
            manifest = self.session / "manifest.json"
            pending_manifest = manifest.with_suffix(".partial")
            pending_manifest.write_text(json.dumps({
                "schema": "nidec.transfer.ros2.v1",
                "episodes": [*self.completed, entry],
            }, indent=2) + "\n")
            pending_manifest.replace(manifest)
            self.completed.append(entry)
        except BaseException:
            if final.exists() and not work.exists():
                final.rename(work)
            self.cancel()
            raise
        self.episode = None
        return final / filename

    def cancel(self):
        """Close and remove an unfinished episode without touching saved data."""
        if self.active:
            if self.file is not None:
                self.file.close()
            shutil.rmtree(self.episode)
            self.episode = None

    def _type(self, kind, *fields):
        return self.store.types[kind](*fields)

    def _header(self, stamp, frame=""):
        sec, nanosec = divmod(stamp, 10**9)
        return self._type("std_msgs/msg/Header", self._type("builtin_interfaces/msg/Time", sec, nanosec), frame)

    def _joint(self, stamp, names, positions):
        empty = np.empty(0, dtype=np.float64)
        return self._type("sensor_msgs/msg/JointState", self._header(stamp), names,
                          np.asarray(positions, dtype=np.float64), empty, empty)

    def _twist(self, stamp, values):
        linear = self._type("geometry_msgs/msg/Vector3", float(values[0]), 0., 0.)
        angular = self._type("geometry_msgs/msg/Vector3", 0., 0., float(values[1]))
        twist = self._type("geometry_msgs/msg/Twist", linear, angular)
        return self._type("geometry_msgs/msg/TwistStamped", self._header(stamp, "chassis"), twist)

    def _pose(self, stamp, values, frame):
        point = self._type("geometry_msgs/msg/Point", *map(float, values[:3]))
        quat = self._type("geometry_msgs/msg/Quaternion", *map(float, values[3:]))
        pose = self._type("geometry_msgs/msg/Pose", point, quat)
        return self._type("geometry_msgs/msg/PoseStamped", self._header(stamp, frame), pose)

    @staticmethod
    def _payload_topic(path):
        return f"/scene/object_pose/{path.strip('/').replace('/', '__')}"

    def _state_messages(self, state, stamp):
        dimension = self._type("std_msgs/msg/MultiArrayDimension", ",".join(_TIMING_FIELDS), 5, 5)
        layout = self._type("std_msgs/msg/MultiArrayLayout", [dimension], 0)
        timing = np.array([state[key] for key in _TIMING_FIELDS[:-1]] + [stamp], dtype=np.uint64)
        yield "/embodi/frame_timing", self._type("std_msgs/msg/UInt64MultiArray", layout, timing)
        yield "/joint_states", self._joint(stamp, state["joint_names"], state["joints"])
        yield "/joint_command", self._joint(stamp, state["joint_names"], state["joint_targets"])
        opened, closed = state["clamp_limits"].T
        for suffix, values in (("state", state["clamps"]), ("command", state["clamp_targets"])):
            percent_open = 100 * np.clip((closed - values) / (closed - opened), 0, 1)
            yield f"/gripper_{suffix}", self._joint(stamp, ["left_gripper", "right_gripper"], percent_open)
            yield f"/clamp/{suffix}", self._joint(stamp, state["clamp_names"], values)
        yield "/chassis/twist", self._twist(stamp, state["chassis_twist"])
        yield "/chassis/command", self._twist(stamp, state["chassis_command"])
        yield "/chassis/pose", self._pose(stamp, state["chassis_pose"], "world")
        yield "/lifter/state", self._joint(stamp, ["lifter_joint"], [state["lift"]])
        yield "/lifter/command", self._joint(stamp, ["lifter_joint"], [state["lift_target"]])
        yield "/lifter/velocity_command", self._type("std_msgs/msg/Float64", state["lift_velocity_command"])
        for side, tool in zip(("left", "right"), state["tools"], strict=True):
            yield f"/{side}_arm/ee_pose", self._pose(stamp, tool, "base_link")
        yield self._payload_topic(state["payload_path"]), self._pose(stamp, state["payload_pose"], "world")

    def _write_message(self, topic, message, stamp):
        kind = message.__msgtype__
        if topic not in self.channels:
            if kind not in self.schemas:
                definition, _ = self.store.generate_msgdef(kind, ros_version=2)
                self.schemas[kind] = self.writer.register_schema(kind, "ros2msg", definition.encode())
            self.channels[topic] = (self.writer.register_channel(topic, "cdr", self.schemas[kind]), kind)
        channel, _ = self.channels[topic]
        data = bytes(self.store.serialize_cdr(message, kind))
        self.writer.add_message(channel, stamp, data, stamp, sequence=self.frames)
        self.counts[topic] += 1

    def _write_sidecars(self, work, filename):
        (work / "simulation.json").write_text(json.dumps({
            **self.metadata, "segment_start_frames": self.segment_starts,
        }, indent=2) + "\n")
        info = {
            "version": 4,
            "storage_identifier": "mcap",
            "relative_file_paths": [filename],
            "duration": {"nanoseconds": self.last_ns - self.first_ns},
            "starting_time": {"nanoseconds_since_epoch": self.first_ns},
            "message_count": sum(self.counts.values()),
            "topics_with_message_count": [
                {
                    "topic_metadata": {
                        "name": topic, "type": kind, "serialization_format": "cdr",
                        "offered_qos_profiles": "",
                    },
                    "message_count": self.counts[topic],
                }
                for topic, (_, kind) in self.channels.items()
            ],
            "compression_format": "",
            "compression_mode": "",
        }
        (work / "metadata.yaml").write_text(yaml.safe_dump({"rosbag2_bagfile_information": info}))
