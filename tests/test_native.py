"""A native run must not silently regain the memory or privileged control."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from safetensors.torch import load_file, save_file

from training.rl.native import (
    NativePolicy,
    expert_parameters,
    load_native,
    save_native,
    schedule,
)
from training.rl.policy import BASE_SHA256


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Module()
        self.model.action_out_proj = torch.nn.Linear(3, 2)
        self.model.vision_backbone = torch.nn.Linear(3, 2)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "policy.safetensors"

    def test_native_round_trip(self):
        save_native(self.model, self.path, "base", "flow", 9)
        w = self.model.action_out_proj.weight.detach().clone()
        with torch.no_grad():
            self.model.action_out_proj.weight.zero_()
        self.assertEqual(load_native(self.model, self.path), "flow")
        torch.testing.assert_close(w, self.model.action_out_proj.weight)
        self.assertEqual(set(load_file(self.path)), {"action_out_proj.weight", "action_out_proj.bias"})

    def test_reject_auxiliary_missing_or_invalid_weights(self):
        params = expert_parameters(self.model)
        meta = dict(kind="nidec_pi05_expert", sampler="endpoint", sha256=BASE_SHA256)
        for extra, fields in [({"memory.parameters": torch.zeros(6)}, {}),
                              ({}, {"kind": "pi05_visual_flow_v1"}),
                              ({}, {"advantage": "positive"}),
                              ({}, {"sha256": "wrong"}),
                              ({"action_out_proj.bias": torch.full((2,), float("nan"))}, {})]:
            save_file({**params, **extra}, self.path, metadata={**meta, **fields})
            with self.assertRaises(ValueError):
                load_native(self.model, self.path)
        save_file({"action_out_proj.weight": params["action_out_proj.weight"]}, self.path, metadata=meta)
        with self.assertRaises(ValueError):
            load_native(self.model, self.path)

    def test_endpoint_is_native_prediction_without_history(self):
        policy = NativePolicy.__new__(NativePolicy)
        policy.device = torch.device("cpu")
        policy.sampler = "endpoint"
        policy.instruction = "task"
        policy.model = Mock(num_steps=1, n_action_steps=50, max_action_dim=32)
        policy.adapter = Mock(return_value={"input": torch.tensor(1.)})
        output = torch.rand(2, 10, 16)
        policy.adapter.env_actions.return_value = output
        rgb, q = torch.zeros(2, 3, 4, 4, 3), torch.rand(2, 16)
        with patch("torch.autocast"):
            self.assertIs(policy.predict(rgb, q, None), output)
        args = policy.model.predict_action.call_args.kwargs
        self.assertEqual(set(args), {"input", "noise"})
        self.assertEqual(args["noise"].abs().sum(), 0.)
        obs = policy.adapter.call_args.args[0]
        self.assertEqual(set(obs), {"states", "main_images", "wrist_images", "task_descriptions"})
        self.assertIs(obs["states"], q)
        self.assertIs(policy.adapter.env_actions.call_args.args[0], policy.model.predict_action.return_value)

    def test_short_schedule(self):
        self.assertEqual(schedule(1, 1, 1.), 1.)
        self.assertAlmostEqual(schedule(101, 101, 1.), .1)


class OnlineTests(unittest.TestCase):
    def test_unexecuted_actions_do_not_cross_episodes(self):
        import numpy as np

        from training.rl.carry import placements, rollout

        class Simulator:
            def __init__(self):
                self.commands = []

            def _exchange(self, packet):
                if isinstance(packet, list):
                    self.k = 0
                    self.seed = packet[0]["seed"]
                else:
                    self.k += 1
                    self.commands.append(packet.copy())
                row = dict(seed=self.seed, steps=self.k*10, stage="normal", tool_delta_mm=np.zeros((2, 3)).tolist(),
                           policy_hold=dict(tilt_deg=0., clearance_m=0., hold_s=0., longest_s=0.),
                           box_pose=np.zeros(7).tolist(), scores=dict(grip=0., lift=0.), closest=.1,
                           peak_lift=0., reason="timeout" if self.k == 6 else "", **{"return": 0.})
                return None, dict(states=np.zeros((1, 16), np.float32), rows=[row])

        env = Simulator()
        actor = Mock(device="cpu")
        trajectory = torch.arange(50).view(1, -1, 1).expand(1, -1, 16)
        actor.predict.side_effect = [trajectory + i*50 for i in range(4)]
        with tempfile.TemporaryDirectory() as home, patch("training.rl.carry.images", return_value=np.zeros(1)):
            for seed in [1, 2]:
                rollout(env, actor, placements(seed, 1), Path(home), execute=50)
        self.assertEqual(actor.predict.call_count, 4)
        np.testing.assert_array_equal(np.concatenate(env.commands, axis=1)[0, :, 0],
                                      np.r_[0:60, 100:160])
