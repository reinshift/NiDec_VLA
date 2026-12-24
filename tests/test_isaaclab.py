"""Opt-in physics regression for the headless DAM task (NIDEC_TEST_ISAACLAB=1)."""

import os
from tempfile import TemporaryDirectory
import unittest

from omegaconf import OmegaConf
import torch
import yaml

from deployment.config import ROOT, load_config
from training.rl.environment import ToteEnv


@unittest.skipUnless(os.getenv("NIDEC_TEST_ISAACLAB") == "1", "Requires the leisaac GPU environment")
class GraspIntegrationTest(unittest.TestCase):
    def test_contact_isolation(self):
        """Only the closing robot may earn grip, then releasing it ends only its episode."""
        settings = yaml.safe_load((ROOT / "configs/fluxvla/rl.yaml").read_text())
        deploy = ROOT / settings["deployment"]
        client = load_config(deploy)["client"]
        params = {key: settings[key] for key in ("isaac_python", "isaaclab", "reward", "expert_reset")}
        params["isaaclab"].update(num_envs=2, branches_per_start=2)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        params.update(deployment=str(deploy), seed=7001, output=directory.name, instruction=client["instruction"])
        cfg = OmegaConf.create(dict(auto_reset=False, ignore_terminations=False, init_params=params))
        env = ToteEnv(cfg, 2, 0, 1, None)
        self.addCleanup(env.close)
        env.set_reset_cycle(["aligned", "normal"])
        obs, _ = env.reset()
        self.assertEqual(obs["states"].shape, (2, 16))
        self.assertEqual(obs["wrist_images"].shape, (2, 2, *obs["main_images"].shape[1:]))
        for key in ("main_images", "wrist_images"):
            frames = obs[key].reshape(-1, *obs[key].shape[-3:])
            self.assertTrue((frames.float().std(dim=(1, 2, 3)) > 1).all())

        commands = obs["states"][:, None].repeat(1, client["execute_steps"], 1)
        commands[0, :, [7, 15]] = 0
        commands[1, :, [7, 15]] = 1
        for _ in range(3):
            _, _, done, _, info = env.chunk_step(commands)
        self.assertFalse(done.any())
        metrics = info[0]["episode"]
        self.assertEqual(metrics["jaw/four_finger_rate"].tolist(), [1., 0.])
        self.assertEqual(metrics["reward/grip"].tolist(), [params["reward"]["weights"]["grip"], 0.])

        commands[0, :, [7, 15]] = 1
        env.chunk_step(commands)
        _, rewards, done, timeout, info = env.chunk_step(commands)
        self.assertTrue(done[0].all() and not done[1].any() and not timeout.any())
        self.assertFalse(rewards[0].any())
        self.assertEqual(info[0]["episode"]["jaw/lost_contact_rate"].tolist(), [1., 0.])
        obs, _ = env.reset()
        self.assertTrue((obs["states"][:, [7, 15]] > .95).all())
        self.assertTrue(torch.isfinite(obs["states"]).all())

        # A video request must still execute exactly one policy chunk.
        commands = obs["states"][:, None].repeat(1, client["execute_steps"], 1)
        _, preview = env._exchange(dict(actions=commands.numpy(), preview_stride=2))
        for i, row in enumerate(preview["rows"]):
            frames = [group[i] for group in preview["preview"]]
            self.assertEqual([frame[0] for frame in frames], list(range(2, client["execute_steps"]+1, 2)))
            self.assertEqual(row["steps"], client["execute_steps"])
            self.assertAlmostEqual(max(frames[-1][1]), preview["evidence"][i, 0], places=3)
            self.assertTrue(all(frame[2].startswith(b"\xff\xd8") for frame in frames))
