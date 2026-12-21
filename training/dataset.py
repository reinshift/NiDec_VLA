"""Read synchronized cameras from the shared video files in LeRobot v3."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from fluxvla.datasets.utils.video_decode import build_lerobot_video_path, decode_video_frames
from fluxvla.engines import TRANSFORMS
from fluxvla.transforms.transform_inputs import ProcessParquetInputs


@TRANSFORMS.register_module()
class ProcessNiDecLeRobotVideo:
    """Reuse FluxVLA's input mapping and resolve each v3 camera's frame."""

    def __init__(self, dataset_root, video_keys, video_backend, **input_options):
        """Index the per-episode camera metadata once.

        Args:
            dataset_root: LeRobot v3 dataset or metadata view directory.
            video_keys: Camera keys in the model's input order.
            video_backend: FluxVLA decoder backend.
            **input_options: Field mapping options from the Tron2 recipe.
        """
        self.root = Path(dataset_root)
        self.video_keys = video_keys
        self.video_backend = video_backend
        self.process_inputs = ProcessParquetInputs(video_keys=[], **input_options)
        self.episodes = {}
        columns = ["episode_index"] + [
            f"videos/{key}/{field}" for key in video_keys
            for field in ("chunk_index", "file_index", "from_timestamp")
        ]
        for path in sorted((self.root / "meta/episodes").rglob("*.parquet")):
            for row in pq.read_table(path, columns=columns).to_pylist():
                self.episodes[row["episode_index"]] = row

    def __call__(self, data):
        """Map the action fields and decode the synchronized camera frames.

        Args:
            data: A sample from FluxVLA's ParquetDatasetV3.

        Returns:
            The mapped sample with camera images and their presence mask.
        """
        inputs = self.process_inputs(data)
        episode = int(data["episode_index"])
        metadata = self.episodes[episode]
        info = data["info"]
        images = []
        for key in self.video_keys:
            path = build_lerobot_video_path(self.root, info, metadata, episode, key)
            timestamp = float(data["timestamp"]) + metadata[f"videos/{key}/from_timestamp"]
            frames = decode_video_frames(path, [timestamp], tolerance_s=0.49 / info["fps"],
                                         backend=self.video_backend)
            images.append(frames[0].numpy())
        inputs["images"] = images
        inputs["img_masks"] = np.ones(len(images), dtype=bool)
        return inputs
