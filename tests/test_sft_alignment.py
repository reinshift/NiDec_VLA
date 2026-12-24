"""SFT observations are post-command snapshots in uninterrupted DAM recordings."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from training.recipe import build_recipe


ROOT = Path(__file__).resolve().parents[1]


class ActionTimingTest(unittest.TestCase):
    def recipe(self, directory, paused=False):
        cfg = yaml.safe_load((ROOT/"configs/fluxvla/transfer.yaml").read_text())
        cfg["fluxvla_root"] = str(ROOT/cfg["fluxvla_root"])
        cfg["training"]["mode"] = "expert"
        cfg["evaluation"].update(every_steps=1, samples_per_episode=8)
        return build_recipe(cfg, directory/"train", directory/"base", directory, paused)

    def test_observation_precedes_action_in_both_splits(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            episodes = folder/"validation/meta/episodes"
            episodes.mkdir(parents=True)
            pq.write_table(pa.table(dict(dataset_from_index=[0, 3], dataset_to_index=[3, 5])),
                           episodes/"part.parquet")
            recipe = self.recipe(folder)
            for key in ("train_dataloader", "val_dataloader"):
                source = recipe[key]["dataset"]["datasets"][0]
                self.assertEqual(source["window_start_idx"], 1)
                self.assertEqual(source.get("image_frame_offset", 0), 0)
                self.assertEqual(source["action_key"], "action")
                self.assertFalse(source["use_delta"])
            # The final observation of each episode cannot supervise a new action.
            self.assertEqual(recipe["runner"]["evaluator"]["sample_indices"], [0, 1, 3])

    def test_pause_reader_keeps_segment_boundaries(self):
        with TemporaryDirectory() as root:
            recipe = self.recipe(Path(root), paused=True)
            source = recipe["train_dataloader"]["dataset"]["datasets"][0]
            self.assertEqual(source["instruction_source"], "subtask")
            self.assertEqual(source["window_start_idx"], 0)
            self.assertFalse(source["supervise_terminal_padding"])


if __name__ == "__main__":
    unittest.main()
