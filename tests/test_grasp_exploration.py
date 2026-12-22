"""CPU checks for temporal exploration and transitions from expert starts."""

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import yaml

from training.rl.exploration import (correlated_noise, sample_sde_steps, shift_jaw_means,
                                     transition_stats, validate_exploration)
from training.rl.metrics import GraspMetrics
from training.rl.expert import reset_schedule
from training.rl.reward import GraspReward

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/fluxvla/rl.yaml").read_text())


class ExplorationTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("rlinf"), "Requires the RLinf training environment")
    def test_separate_gradient_clipping(self):
        """A large actor gradient must leave a small critic gradient unchanged."""
        from training.rl.checkpoint import TrainableStrategy

        model = torch.nn.Module()
        model.expert = torch.nn.Linear(2, 1, bias=False)
        model.value_head = torch.nn.Linear(2, 1, bias=False)
        optim = SimpleNamespace(clip_grad=1., critic_clip_grad=.5)
        strategy = SimpleNamespace(_dp_group=None, cfg=SimpleNamespace(optim=optim))
        model.expert.weight.grad = torch.tensor([[300., 400.]])
        model.value_head.weight.grad = torch.tensor([[.3, 0.]])
        raw = TrainableStrategy.clip_grad_norm_(strategy, model)
        self.assertAlmostEqual(raw, np.hypot(500., .3), places=4)
        torch.testing.assert_close(model.expert.weight.grad, torch.tensor([[.6, .8]]))
        torch.testing.assert_close(model.value_head.weight.grad, torch.tensor([[.3, 0.]]))
        model.value_head.weight.grad = torch.tensor([[3., 4.]])
        TrainableStrategy.clip_grad_norm_(strategy, model)
        self.assertAlmostEqual(strategy.last_norms["critic/grad_norm_clipped"], .5, places=5)
        model.expert.weight.grad.fill_(float("nan"))
        self.assertFalse(np.isfinite(TrainableStrategy.clip_grad_norm_(strategy, model)))

    def test_reset_curriculum(self):
        """Check the five assistance levels and the absolute resume index."""
        options = CONFIG["expert_reset"]
        schedule = reset_schedule(options, 10, 2)
        self.assertEqual(len(schedule), 20)
        self.assertEqual(schedule[:2], ["aligned", "normal"])
        self.assertEqual([schedule[i:i+4].count("normal") for i in range(0, 20, 4)], [1, 1, 2, 3, 4])
        self.assertEqual(schedule[6*2:7*2], ["approach", "normal"])
        full = reset_schedule(options, 100, 2)
        self.assertEqual([full[i:i+40].count("normal") for i in range(0, 200, 40)], [5, 10, 20, 30, 40])
        self.assertEqual(reset_schedule(dict(schedule=["normal", "aligned"],
                                             approach_fraction=[.6, .9]), 2, 2), ["normal", "aligned"] * 2)
        with self.assertRaises(ValueError):
            reset_schedule(dict(options, curriculum=[["closed"]]), 10, 2)

    def test_sample_steps(self):
        """Draw two distinct earlier positions per row plus the final step."""
        options = CONFIG["exploration"]
        def draw():
            return sample_sde_steps(options, 10, 512, "cpu", torch.Generator().manual_seed(1))

        indices = draw()
        torch.testing.assert_close(indices, draw())
        self.assertTrue((indices.diff(dim=1) > 0).all())
        self.assertTrue((indices[:, -1] == 9).all())
        self.assertEqual(indices.unique(dim=0).shape, (36, 3))
        fixed = sample_sde_steps(dict(options, step_selection="suffix"), 10, 2, "cpu")
        self.assertEqual(fixed.tolist(), [[7, 8, 9]] * 2)
        with self.assertRaises(ValueError):
            validate_exploration(dict(options, step_selection="bad"), 10)

    @unittest.skipUnless(find_spec("rlinf") and torch.cuda.is_available(),
                         "FluxVLA queries CUDA capabilities during import")
    def test_replay_sampled_steps(self):
        """Match all sampled log probabilities after reshuffling mixed timesteps."""
        from training.rl.policy import ToteFlowPolicy

        class TinyPolicy(ToteFlowPolicy):
            device = torch.device("cpu")
            model_action_horizon = 18
            model_action_dim = 32

            def __init__(self):
                torch.nn.Module.__init__(self)
                self.exploration = CONFIG["exploration"]
                self.scales = self.exploration["step_scales"]
                self.jaw_shift = self.exploration["jaw_shift_steps"]
                self.rho = self.exploration["temporal_correlation"]
                self.num_steps, self.noise_level = 10, .5
                self.action_chunk, self.action_env_dim = 10, 16
                self.rollout_micro_batch_size = 4
                self.observation_adapter = SimpleNamespace(env_actions=lambda x, n, d, **kw: x[:, :n, :d])
                self.slope = torch.nn.Parameter(torch.tensor(.3))

            def _prepare_obs(self, env):
                return env

            def _prefix(self, obs):
                return obs["states"], None, None

            def _velocity(self, obs, mask, cache, x, time):
                return self.slope * x + time[:, None, None]

            def _value(self, hidden, mask):
                return hidden[:, 0]

        policy = TinyPolicy()
        # The earliest draw is capped, including the quadratic SDE mean correction.
        x = torch.ones(2, 18, 32)
        mean, std = policy._distribution(x, torch.zeros_like(x), torch.tensor([0, 0]),
                                         torch.tensor([1., .15]))
        limit = CONFIG["exploration"]["max_step_std"]
        torch.testing.assert_close(std[:, 0, 0], torch.tensor([limit, limit * .15]))
        torch.testing.assert_close(mean, 1. - std.square() / 2)
        obs = {key: torch.ones(8, 16) for key in ("images", "img_masks", "lang_tokens", "lang_masks", "states")}
        obs["states"][::2, 7] = .3
        actions, rollout = policy.predict_action(obs, mode="train", rng=torch.Generator().manual_seed(7))
        inputs = rollout["forward_inputs"]
        torch.testing.assert_close(inputs["noise_scale"].flatten(), torch.tensor([.15, 1.] * 4))
        self.assertTrue((inputs["jaw_shift"][::2] == 0).all())
        torch.testing.assert_close(actions, inputs["sde_samples"][:, -1])
        self.assertGreater(inputs["sde_steps"].unique(dim=0).shape[0], 2)
        perm = torch.tensor([4, 7, 1, 5, 0, 2, 3, 6])
        replay = policy.default_forward({k: v[perm] for k, v in inputs.items()})
        torch.testing.assert_close(replay["logprobs"], rollout["prev_logprobs"][perm])
        replay["logprobs"].sum().backward()
        self.assertTrue(torch.isfinite(policy.slope.grad) and policy.slope.grad.abs() > 0)

    def test_joint_closure_offset(self):
        """Only the shared jaw timing changes, with gradients through lookahead."""
        means = torch.arange(3*15*16, dtype=torch.float32).reshape(3, 15, 16).requires_grad_()
        actual = shift_jaw_means(means, torch.tensor([[-2], [0], [5]]), 10)
        arms = [i for i in range(16) if i not in (7, 15)]
        torch.testing.assert_close(actual[:, :, arms], means[:, :10, arms])
        for jaw in (7, 15):
            torch.testing.assert_close(actual[0, :, jaw], means[0, [0, 0, *range(8)], jaw])
            torch.testing.assert_close(actual[1, :, jaw], means[1, :10, jaw])
            torch.testing.assert_close(actual[2, :, jaw], means[2, 5:, jaw])
        actual.sum().backward()
        self.assertEqual(means.grad[2, 14, 7].item(), 1.)
        self.assertEqual(means.grad[2, 0, 15].item(), 0.)

    def test_conditional_density(self):
        """Compare PPO's conditional sum to an independent multivariate normal."""
        rho = .97
        shape = (2, 10, 3)
        rng = torch.Generator().manual_seed(17)
        mean = torch.randn(shape, dtype=torch.float64, generator=rng).requires_grad_()
        std = torch.rand(shape, dtype=torch.float64, generator=rng) + .01
        residual = correlated_noise(mean, rho, rng)
        sample = mean.detach() + std * residual
        lp, entropy = transition_stats(sample, mean, std, rho)
        t = torch.arange(10, dtype=torch.float64)
        kernel = rho ** (t[None] - t[:, None]).abs()
        scale = std.transpose(1, 2)
        covariance = scale.unsqueeze(-1) * kernel * scale.unsqueeze(-2)
        dist = torch.distributions.MultivariateNormal(mean.transpose(1, 2), covariance)
        expected = dist.log_prob(sample.transpose(1, 2))
        torch.testing.assert_close(lp.sum(1), expected)
        torch.testing.assert_close(entropy.sum(1), dist.entropy())
        torch.testing.assert_close(torch.autograd.grad(lp.sum(), mean)[0],
                                   torch.autograd.grad(expected.sum(), mean)[0])

    def test_sampling(self):
        """Verify unit variance, temporal correlation and independent channels."""
        draws = correlated_noise(torch.empty(4096, 10, 2), .97, torch.Generator().manual_seed(876))
        self.assertAlmostEqual(draws.std().item(), 1, delta=.035)
        correlation = torch.corrcoef(draws.flatten(1).T)
        self.assertAlmostEqual(correlation[0, 2].item(), .97, delta=.008)
        self.assertAlmostEqual(correlation[0, 1].item(), 0, delta=.05)
        with self.assertRaises(ValueError):
            validate_exploration(dict(CONFIG["exploration"], temporal_correlation=1), 10)

    def test_expert_credit(self):
        """Do not pay for alignment completed by the expert before control."""
        grasp = yaml.safe_load((ROOT / "configs/auto_grasp.yaml").read_text())
        reward = GraspReward(CONFIG["reward"], grasp, 120, np.array([[0., .0135]] * 2), 42.)
        reward.initial_alignment = reward.alignment(.006, 1.)
        for _ in range(50):
            reward.update(.006, 1., False, np.zeros(2), 0., -.3, 42., 0., True)
        self.assertEqual(reward.scores["align"], 0.)
        self.assertAlmostEqual(reward.total, -CONFIG["reward"]["approach_cost_per_s"] * 50 / 120)
        for _ in range(30):
            reward.update(.006, 1., True, np.full(2, .010), 0., -.3, 42., 0., True)
        self.assertEqual(reward.scores["grip"], CONFIG["reward"]["weights"]["grip"])
        self.assertAlmostEqual(reward.scores["approach_time"],
                               -CONFIG["reward"]["approach_cost_per_s"] * (50 + reward.window) / 120)

    def test_metrics_by_start(self):
        """An assisted success must not be added to the normal start rate."""
        from unittest.mock import Mock
        metrics = GraspMetrics(Mock(log_path="."), 2, 10)
        data = {"env/num_trajectories": 2, "env/complete": 1, "env/steps": 300,
                "env/return": 12, "env/success": .5, "env/timeout": .5,
                "env/jaw/both_closed_rate": .5, "env/jaw/close_gap_ms": 12.5,
                "env/jaw/stable_grip_rate": .5, "env/jaw/peak_rim_drift_mm": 2.5,
                "env/reward/approach_time": -.16, "env/reward/stability": .75}
        for name, success in (("aligned", 1), ("normal", 0)):
            prefix = f"env/reset/{name}"
            data.update({f"{prefix}/fraction": .5, f"{prefix}/return": .5 * (1 + 22 * success),
                         f"{prefix}/success": .5 * success, f"{prefix}/grip": .5 * success})
        row = metrics._episodes(data)
        self.assertEqual(row["normal/success_rate"], 0)
        self.assertEqual(row["RL/assistance_rate"], .5)
        self.assertEqual(row["aligned/success_rate"], 1)
        self.assertEqual(row["aligned/reward"], 23)
        self.assertEqual(row["jaw/close_gap_ms"], 25.)
        self.assertEqual(row["jaw/peak_rim_drift_mm"], 5.)
        self.assertEqual(row["reward/approach_time"], -.16)
        self.assertEqual(row["reward/stability"], .75)
        self.assertNotIn("approach/success_rate", row)


class StabilityTest(unittest.TestCase):
    def setUp(self):
        self.grasp = yaml.safe_load((ROOT / "configs/auto_grasp.yaml").read_text())
        self.cfg = CONFIG["reward"]
        self.limits = np.array([[0., .0135]] * 2)
        self.reward = GraspReward(self.cfg, self.grasp, 120, self.limits, 42.)

    def tick(self, contact=True, drift=0., lift=0., clearance=-.3, tilt=42.):
        """Move only the right rim point relative to its tool."""
        points = np.array([[0., 0., 0.], [drift, 0., 0.]])
        self.reward.update(.006, 1., contact, np.full(2, .010), lift, clearance, tilt, 0., False, points)

    def test_approach_clock(self):
        """Repeating the best approach loses time and cannot earn alignment twice."""
        for hz in (60, 120):
            reward = GraspReward(self.cfg, self.grasp, hz, self.limits, 42.)
            for i in range(2 * hz):
                reward.update(.04 if i % 2 else .01, 1., False, np.zeros(2), 0., -.3, 42., 0., True)
                if i == hz - 1:
                    first = reward.total
            self.assertAlmostEqual(first - reward.total, self.cfg["approach_cost_per_s"])
            self.assertAlmostEqual(reward.scores["align"], self.cfg["weights"]["align"])
            reward.fail("lost_contact")
            terminal = reward.total
            reward.update(.006, 1., False, np.zeros(2), 0., -.3, 42., 0., True)
            self.assertEqual(reward.total, terminal)

    def test_rigid_transport(self):
        """Whole-body rotation and translation must not look like local slip."""
        from scipy.spatial.transform import Rotation
        from training.rl.isaac import rim_in_tools

        anchors = np.array([[-.2, -.025, .141], [.2, -.025, .141]])
        box = np.array([0., 0., 0., 0., 0., 0., 1.])
        tools = np.stack([box, box])
        tools[:, :3] = anchors + np.array([0., .005, .16])
        original = rim_in_tools(box, tools, anchors)
        rot = Rotation.from_euler("xy", [42, 15], degrees=True)
        box[:3], box[3:] = [.5, .3, 1.], rot.as_quat()
        tools[:, :3], tools[:, 3:] = rot.apply(tools[:, :3]) + box[:3], rot.as_quat()
        np.testing.assert_allclose(rim_in_tools(box, tools, anchors), original, atol=1e-8)

    def test_progress_and_slip(self):
        """Bound progress credit and detect unilateral slip even with four contacts."""
        for _ in range(self.reward.window):
            self.tick()
        cost = self.reward.scores["approach_time"]
        self.assertEqual(self.reward.scores["stability"], 0.)
        self.tick(lift=.03)
        self.assertGreater(self.reward.scores["stability"], 0.)
        self.tick(lift=.03, clearance=.02, tilt=1.)
        full = self.cfg["weights"]["stability"]
        self.assertAlmostEqual(self.reward.scores["stability"], full)
        for _ in range(30):
            self.tick(lift=.03)
            self.tick(lift=.03, clearance=.02, tilt=1.)
        self.assertAlmostEqual(self.reward.scores["stability"], full)
        self.assertEqual(self.reward.scores["approach_time"], cost)
        self.tick(drift=self.cfg["stability_drift_m"])
        self.tick()
        self.assertAlmostEqual(self.reward.scores["stability"], full / np.e)
        for _ in range(self.reward.window - self.reward.required):
            self.tick(contact=False)
        self.assertIsNone(self.reward.done)
        self.tick(contact=False)
        self.assertEqual(self.reward.done, "lost_contact")
        self.assertEqual(self.reward.scores["stability"], 0.)
        self.reward.finish(True)
        self.assertEqual(self.reward.scores["hold"], 0.)


if __name__ == "__main__":
    unittest.main()
