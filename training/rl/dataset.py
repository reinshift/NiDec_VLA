"""LeRobot v3 for sparse camera observations on the 30 Hz simulator action clock."""

from contextlib import ExitStack
import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from training.recipe import CAMERAS, POLICY_CHANNELS

CHANNELS = [*POLICY_CHANNELS, "head_pitch_Joint", "head_yaw_Joint", "linear_x", "angular_z", "lifter_joint"]
FPS = 30
VIDEO = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
DATA = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


def _video(stack, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    container = stack.enter_context(av.open(str(path), "w"))
    stream = container.add_stream("libx264rgb", rate=FPS)
    stream.width = stream.height = 224
    stream.pix_fmt = "rgb24"
    stream.thread_count = 1
    stream.options = {"crf": "0", "preset": "ultrafast", "g": "50"}

    def encode(frame):
        for packet in stream.encode(frame):
            container.mux(packet)

    stack.callback(encode, None)
    return encode


def _stats(values):
    return dict(count=[len(values)], mean=values.mean(0, dtype=np.float64).tolist(),
                std=values.std(0, dtype=np.float64).tolist(), min=values.min(0).tolist(),
                max=values.max(0).tolist(), q01=np.quantile(values, .01, axis=0).tolist(),
                q99=np.quantile(values, .99, axis=0).tolist())


def _fields():
    features = {k: dict(dtype="float32", shape=[21], names=CHANNELS)
                for k in ("observation.state", "action", "control.target", "policy.native")}
    for k in ("timestamp", "index", "frame_index", "episode_index", "task_index", "source.step"):
        features[k] = dict(dtype="float32" if k == "timestamp" else "int64", shape=[1], names=None)
    for k in ("observation.valid", "state.valid", "action.valid", "target.valid", "native.valid"):
        features[k] = dict(dtype="bool", shape=[1], names=None)
    for k in CAMERAS:
        features[k] = dict(dtype="video", shape=[224, 224, 3], names=["height", "width", "channels"],
                           info={"video.height": 224, "video.width": 224, "video.codec": "h264",
                                 "video.pix_fmt": "gbrp", "video.fps": FPS, "video.channels": 3,
                                 "video.is_depth_map": False, "has_audio": False})
    return features


def _columns(ep, n, index, start):
    # The observation at tick t precedes the command recorded on row t+1.
    ticks = np.asarray(ep["ticks"], dtype=np.int64)
    if ticks[0] != 0 or ticks[-1] > n or np.any(np.diff(ticks) <= 0):
        raise ValueError("Invalid observation times")
    frames = np.arange(n+1)
    seen = np.isin(frames, ticks)
    last = np.searchsorted(ticks, frames, side="right")-1
    fields = dict(timestamp=(frames/FPS).astype(np.float32), index=frames+start, frame_index=frames,
                  episode_index=np.full_like(frames, index), task_index=np.zeros_like(frames))
    fields["source.step"] = 4*frames
    fields["observation.valid"] = seen
    if "commands" not in ep and "targets" not in ep:
        raise ValueError("Missing actions")
    for column, name, flag in (("observation.state", "states", "state.valid"),
                               ("action", "commands" if "commands" in ep else "targets", "action.valid"),
                               ("control.target", "targets", "target.valid"),
                               ("policy.native", "native", "native.valid")):
        values = np.zeros((n+1, len(CHANNELS)), np.float32)
        if name in ep:
            src = np.asarray(ep[name])
            state = name == "states"
            if src.shape != (len(ticks) if state else n, 16) or not np.isfinite(src).all():
                raise ValueError(f"Invalid {name} sequence")
            if state:
                values[:, :16] = src[last]
            else:
                values[1:, :16] = src
            fields[flag] = seen if state else frames > 0
        else:
            fields[flag] = np.zeros_like(seen)
        fields[column] = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), len(CHANNELS))
    return pa.table(fields), last


def write_dataset(root, episodes, instruction):
    """Write complete episodes. Held video frames fill playback gaps, never supervision."""
    import pandas as pd

    root = Path(root)
    meta = root/"meta"
    (meta/"episodes/chunk-000").mkdir(parents=True)
    (root/"data/chunk-000").mkdir(parents=True)
    rows, tables = [], []
    start = 0
    with ExitStack() as files:
        for i, (record, sample) in enumerate(episodes):
            n = record["steps"]
            images = np.asarray(sample["images"])
            if images.shape != (len(sample["ticks"]), 3, 224, 224, 3) or images.dtype != np.uint8:
                raise ValueError("Expected synchronized three-camera RGB observations")
            if i % 12 == 0:
                files.close()
                shard = i // 12
                encoders = [_video(files, root/VIDEO.format(video_key=k, chunk_index=0, file_index=shard))
                            for k in CAMERAS]
                offset = 0
            table, last = _columns(sample, n, i, start)
            row = dict(episode_index=i, tasks=[instruction], length=n+1, dataset_from_index=start,
                       dataset_to_index=start+n+1, seed=record["seed"], success=record["success"],
                       kind=record["kind"], reason=record["reason"], obs_stride=record["obs_stride"],
                       action_source="commands" if "commands" in sample else "targets",
                       details=json.dumps(record, allow_nan=False, default=lambda x: x.item()))
            row.update({"data/chunk_index": 0, "data/file_index": 0,
                        "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0})
            for j, key in enumerate(CAMERAS):
                prefix = f"videos/{key}/"
                row.update({prefix+"chunk_index": 0, prefix+"file_index": shard,
                            prefix+"from_timestamp": offset/FPS, prefix+"to_timestamp": (offset+n+1)/FPS})
                for pos in last:
                    encoders[j](av.VideoFrame.from_ndarray(images[pos, j], format="rgb24"))
            start += n+1
            offset += n+1
            rows.append(row)
            tables.append(table)
    if not rows:
        raise ValueError("No episodes to publish")
    data = pa.concat_tables(tables)
    pq.write_table(data, root/DATA.format(chunk_index=0, file_index=0), compression="zstd")
    pq.write_table(pa.Table.from_pylist(rows), meta/"episodes/chunk-000/file-000.parquet")
    pd.DataFrame({"task_index": [0]}, index=[instruction]).to_parquet(meta/"tasks.parquet")
    info = dict(codebase_version="v3.0", robot_type="DAM_Tron2A", total_episodes=len(rows),
                total_frames=start, total_tasks=1, total_videos=3*(shard+1), total_chunks=1,
                chunks_size=1000, data_files_size_in_mb=100, video_files_size_in_mb=200,
                fps=FPS, splits={"train": f"0:{len(rows)}"}, data_path=DATA, video_path=VIDEO,
                features=_fields(), sparse_observations=True, recorded_channels=list(POLICY_CHANNELS))
    layout = dict(frame="absolute", mode=None, names=CHANNELS, relative_indices=[], relative_names=[],
                  keep_absolute_keys=CHANNELS)
    stats = {}
    for key, mask in (("observation.state", "state.valid"), ("action", "action.valid")):
        values = data[key].filter(data[mask])
        if len(values):
            stats[key] = _stats(np.asarray(values.to_pylist(), dtype=np.float32))
    for key, content in (("action_space", layout), ("stats", stats), ("info", info)):
        (meta/f"{key}.json").write_text(json.dumps(content, indent=2)+"\n")


def read_dataset(root):
    """Recover measured observations and every original control tick, without padding."""
    root = Path(root)
    data = pq.read_table(root/DATA.format(chunk_index=0, file_index=0))
    rows = pq.read_table(root/"meta/episodes/chunk-000/file-000.parquet").to_pylist()
    with ExitStack() as files:
        shard = None
        for row in rows:
            idx = row[f"videos/{CAMERAS[0]}/file_index"]
            if idx != shard:
                files.close()
                shard = idx
                streams = [files.enter_context(av.open(str(root/VIDEO.format(
                    video_key=k, chunk_index=0, file_index=idx)))).decode(video=0) for k in CAMERAS]
            chunk = data.slice(row["dataset_from_index"], row["length"])
            valid = chunk["observation.valid"].to_numpy()
            if not np.array_equal(chunk["action.valid"].to_numpy(), np.arange(len(chunk)) > 0):
                raise ValueError("Discontinuous action sequence")
            frames = []
            for stream in streams:
                camera = []
                for measured in valid:
                    frame = next(stream)
                    if measured:
                        camera.append(frame.to_ndarray(format="rgb24"))
                frames.append(camera)
            sample = dict(images=torch.from_numpy(np.stack(frames, axis=1)),
                          ticks=torch.from_numpy(np.flatnonzero(valid)))
            for key, name, mask in (("observation.state", "states", "state.valid"),
                                    ("action", row["action_source"], "action.valid"),
                                    ("control.target", "targets", "target.valid"),
                                    ("policy.native", "native", "native.valid")):
                values = chunk[key].filter(chunk[mask])
                if len(values):
                    sample[name] = torch.tensor(values.to_pylist(), dtype=torch.float32)[:, :16].contiguous()
            yield json.loads(row["details"]), sample
