"""Regression checks for reward selection and compact deployment weights."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from safetensors.torch import load_file, save_file
import torch

from training.rl.best import BestPolicy, policy_metadata, resolve_resume, save_policy
from training.rl.metrics import GraspMetrics


class BestPolicyTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "sft"
        self.base.write_bytes(b"frozen")
        self.model = torch.nn.Module()
        self.model.expert = torch.nn.Linear(2, 1)
        self.model.backbone = torch.nn.Linear(2, 1).requires_grad_(False)
        self.model.value_head = torch.nn.Linear(2, 1)
        self.worker = Mock()
        self.worker.save_best_policy.side_effect = self.export
        self.actor = Mock()
        self.actor.save_checkpoint.side_effect = self.snapshot
        self.best = BestPolicy(self.actor, self.worker, self.root)

    def snapshot(self, path, step):
        """Simulate the completion markers produced by the actor ranks."""
        root = Path(path)
        self.assertEqual(root.parent.name, f"global_step_{step}")
        (root / "base.json").write_text("{}")
        (root / "trainable_dcp").mkdir()
        (root / "trainable_dcp" / ".metadata").touch()
        return Mock()

    def export(self, path, update, reward):
        """Emulate the blocking rollout RPC without Isaac or Ray."""
        save_policy(self.model, path, self.base, update, reward)
        return Mock()

    def test_selection_by_actual_start(self):
        """All-assisted updates skip selection and mixed ones use only normal returns."""
        logger = Mock(log_path=str(self.root))
        metrics = GraspMetrics(logger, 2, 10, self.best)

        def log_pair(step, pair):
            data = {"env/num_trajectories": 2, "env/complete": 1, "env/steps": 500,
                    "env/return": sum(score for _, score in pair) / 2,
                    "env/success": 0., "env/timeout": 1.}
            for stage in ("aligned", "approach", "normal"):
                scores = [score for name, score in pair if name == stage]
                prefix = f"env/reset/{stage}"
                data.update({f"{prefix}/fraction": len(scores) / 2, f"{prefix}/return": sum(scores) / 2,
                             f"{prefix}/success": 0., f"{prefix}/grip": 0.})
            metrics.before_update(data, step)
            metrics.log(data, step)
            metrics.log({"train/actor/policy_loss": 0., "train/critic/value_loss": 0.}, step)
            return logger.log.call_args.args[0]

        assisted = log_pair(0, [("aligned", 23.), ("approach", 19.)])
        self.assertNotIn("RL/best_reward", assisted)
        self.assertFalse(self.best.path.exists())
        mixed = log_pair(1, [("aligned", 23.), ("normal", -3.)])
        self.assertEqual(mixed["RL/reward"], 10.)
        self.assertEqual(mixed["RL/best_reward"], -3.)
        normal = log_pair(2, [("normal", 4.), ("normal", -2.)])
        self.assertEqual(normal["RL/best_reward"], 1.)
        self.assertEqual(normal["RL/best_update"], 3)
        log_pair(3, [("normal", 0.), ("approach", 23.)])
        log_pair(4, [("aligned", 23.), ("aligned", 23.)])
        self.assertEqual(self.worker.save_best_policy.call_count, 2)
        self.assertEqual(self.actor.save_checkpoint.call_count, 2)
        self.assertEqual(len(metrics.rewards), 5)
        record = policy_metadata(self.best.path)
        self.assertEqual(record["selection_metric"], "normal/reward")
        self.assertEqual(record["update"], "3")

    def test_resume_ignores_previous_scoring_rule(self):
        """Legacy records containing assisted scores cannot block a new winner."""
        save_file({"expert.bias": torch.zeros(1)}, self.best.path,
                  metadata={"kind": "nidec_pi05_expert", "update": "1", "reward": "23"})
        child = self.root / "child"
        child.mkdir()
        with self.assertRaisesRegex(ValueError, "cannot restore PPO"):
            resolve_resume(self.best.path)
        resumed = BestPolicy(self.actor, self.worker, child, self.root / "global_step_2")
        self.assertFalse(resumed.path.exists())
        self.assertEqual(resumed.consider(-1., 3)["RL/best_reward"], -1.)

    def test_strict_improvement(self):
        """Negative rewards, ties and lower scores must retain the true winner."""
        for update, reward in enumerate([-4., -1., -1., -2.], 1):
            self.model.expert.bias.data.fill_(update)
            metrics = self.best.consider(reward, update)
        self.assertEqual(metrics, {"RL/best_reward": -1., "RL/best_update": 2})
        self.assertEqual(self.worker.save_best_policy.call_count, 2)
        self.assertEqual(policy_metadata(self.best.path)["policy_step"], "1")
        weights = load_file(self.best.path)
        self.assertEqual(set(weights), {"expert.bias", "expert.weight"})
        self.assertEqual(weights["expert.bias"].item(), 2.)

    def test_failed_save(self):
        """A failed write leaves the previous weights and score intact."""
        self.best.consider(2., 1)
        with patch("training.rl.best.save_file", side_effect=OSError("full")):
            with self.assertRaises(OSError):
                self.best.consider(4., 2)
        self.assertEqual(self.best.reward, 2.)
        self.assertEqual(policy_metadata(self.best.path)["update"], "1")
        self.assertEqual(resolve_resume(self.best.best).name, "global_step_0")
        self.assertEqual(len(list(self.root.glob(".best-*"))), 1)
        self.actor.save_checkpoint.return_value.wait.side_effect = OSError("full")
        self.actor.save_checkpoint.side_effect = None
        with self.assertRaises(OSError):
            self.best.consider(5., 3)
        self.assertEqual(policy_metadata(self.best.path)["update"], "1")
        self.assertEqual(len(list(self.root.glob(".best-*"))), 1)

    def test_resume(self):
        """Continue the record without overwriting the parent run's file."""
        self.best.consider(4., 3)
        child = self.root / "child"
        child.mkdir()
        resumed = BestPolicy(self.actor, self.worker, child, self.root / "global_step_4")
        self.assertEqual(resumed.consider(2., 5)["RL/best_update"], 3)
        resumed.consider(5., 6)
        self.assertEqual(policy_metadata(resumed.path)["update"], "6")
        self.assertEqual(policy_metadata(self.best.path)["update"], "3")

    def test_direct_resume(self):
        """Resume the pre-update winner and keep it even if the parent improves."""
        self.best.consider(4., 3)
        root = resolve_resume(self.best.best)
        self.assertEqual(root.name, "global_step_2")
        self.assertEqual(root, resolve_resume(self.best.path))
        child = self.root / "branch"
        child.mkdir()
        resumed = BestPolicy(self.actor, self.worker, child, self.best.best)
        self.best.consider(5., 4)
        self.assertEqual(resumed.consider(3., 3)["RL/best_reward"], 4.)
        self.assertEqual(resolve_resume(child / "best").name, "global_step_2")
        self.assertEqual(len(list(self.root.glob(".best-*"))), 1)
        earlier = self.root / "earlier"
        earlier.mkdir()
        branch = BestPolicy(self.actor, self.worker, earlier, self.root / "global_step_1")
        self.assertFalse(branch.path.exists())

    @unittest.skipUnless(find_spec("rlinf"), "Requires the RLinf training environment")
    def test_native_loop(self):
        """The actual synchronous loop must score and save before calling PPO."""
        from contextlib import nullcontext
        from rlinf.runners.embodied_runner import EmbodiedRunner
        from training.rl.runner import score_before_training

        metrics = GraspMetrics(Mock(log_path=str(self.root)), 2, 10, self.best)
        runner = Mock(actor=self.actor, rollout=self.worker, metric_logger=metrics,
                      global_step=2, max_steps=3, weight_sync_interval=1, reward=None,
                      overlap_env_bootstrap=False, cfg=SimpleNamespace(runner={}))
        runner.timer = lambda *args, **kwargs: nullcontext()
        runner._should_profile_step.return_value = False
        data = {"complete": [1, 1], "steps": [200, 200], "return": [10, 2],
                "success": [1, 0], "timeout": [0, 1], "reset/normal/fraction": [0, 1],
                "reset/normal/return": [0, 2], "reset/normal/grip": [0, 0],
                "reset/normal/success": [0, 0]}
        runner.env.interact.return_value.wait.return_value = [
            {key: torch.tensor(value) for key, value in data.items()}]

        def update_actor():
            self.model.expert.bias.data.fill_(2.)
            return Mock()

        self.model.expert.bias.data.fill_(1.)
        self.actor.run_training.side_effect = update_actor
        score_before_training(runner)
        EmbodiedRunner.run(runner)
        self.assertEqual(runner.global_step, 3)
        self.assertEqual(self.best.reward, 2.)
        self.assertEqual(self.model.expert.bias.item(), 2.)
        self.assertEqual(load_file(self.best.path)["expert.bias"].item(), 1.)
        self.assertEqual(resolve_resume(self.best.best).name, "global_step_2")

    @unittest.skipUnless(find_spec("rlinf"), "Requires the RLinf training environment")
    def test_training_roundtrip(self):
        """Recover both heads, Adam moments, scheduler and the exact next CPU step."""
        from copy import deepcopy
        from rlinf.scheduler.worker.worker import Worker
        from training.rl.checkpoint import TrainableStrategy

        strategy = TrainableStrategy(SimpleNamespace(model=SimpleNamespace(model_path=str(self.base))), 1)

        def make_optimizer(model):
            opt = torch.optim.AdamW([{"params": model.expert.parameters(), "lr": .002},
                                     {"params": model.value_head.parameters(), "lr": .004}])
            return opt, torch.optim.lr_scheduler.StepLR(opt, 1, .9)

        def train(model, opt, lr):
            opt.zero_grad()
            x = torch.randn(4, 2)
            (model.expert(x).sum() + model.value_head(x).sum()).backward()
            opt.step()
            lr.step()

        optimizer, scheduler = make_optimizer(self.model)

        def snapshot(path, step):
            strategy.save_checkpoint(self.model, optimizer, scheduler, path)
            return Mock()

        self.actor.save_checkpoint.side_effect = snapshot
        with (patch("training.rl.checkpoint.dist.get_rank", return_value=0),
              patch("training.rl.checkpoint.dist.barrier"),
              patch.object(Worker, "torch_platform", Mock(is_available=lambda: False))):
            for step in (0, 1):
                self.best.consider(step + 1., step + 1)
                self.assertEqual(bool(optimizer.state), bool(step))
                root = resolve_resume(self.best.best) / "actor"
                rng = torch.get_rng_state()
                restored = deepcopy(self.model)
                for p in restored.parameters():
                    p.data.add_(1.)
                frozen = restored.backbone.weight.detach().clone()
                opt, lr = make_optimizer(restored)
                torch.rand(3)
                strategy.load_checkpoint(restored, opt, lr, root)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertTrue(torch.equal(frozen, restored.backbone.weight))
                self.assertEqual(scheduler.state_dict(), lr.state_dict())
                self.assertEqual(bool(opt.state), bool(step))
                for name, p in self.model.named_parameters():
                    if p.requires_grad:
                        other = restored.get_parameter(name)
                        self.assertTrue(torch.equal(other, p))
                        if step:
                            for key in ("step", "exp_avg", "exp_avg_sq"):
                                self.assertTrue(torch.equal(optimizer.state[p][key], opt.state[other][key]))
                train(self.model, optimizer, scheduler)
                torch.set_rng_state(rng)
                train(restored, opt, lr)
                for name, p in self.model.named_parameters():
                    if p.requires_grad:
                        self.assertTrue(torch.equal(p, restored.get_parameter(name)))
