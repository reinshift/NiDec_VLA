import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import torch

from training.rl.dataset import read_dataset, write_dataset
from training.rl.features import pool_prefix
from training.rl.sparse_recap import DistributionalValue, Outcome, flow_matching, indicators
from training.rl.sparse_training import fit_policy, fit_value, pack_episodes, policy_batches


class SparseRecapTest(unittest.TestCase):
    def test_sparse_dataset_round_trip(self):
        record = dict(seed=12, success=False, reason="timeout", kind="failure", steps=11, obs_stride=10)
        episode = dict(images=torch.randint(256, (2, 3, 224, 224, 3), dtype=torch.uint8),
                       ticks=torch.tensor([0, 10]), states=torch.randn(2, 16), commands=torch.randn(11, 16))
        with TemporaryDirectory() as tmp:
            write_dataset(tmp, [(record, episode)], "pick")
            data = pq.read_table(Path(tmp)/"data/chunk-000/file-000.parquet")
            for key in ("observation.valid", "state.valid"):
                self.assertEqual(data[key].to_pylist(), [i in (0, 10) for i in range(12)])
            self.assertEqual(data["action.valid"].to_pylist(), [False] + [True]*11)
            self.assertEqual(data["action"][1].as_py()[:16], episode["commands"][0].tolist())
            [(labels, recovered)] = read_dataset(tmp)
            self.assertEqual(labels, record)
            self.assertEqual(episode.keys(), recovered.keys())
            for key in episode:
                self.assertTrue(torch.equal(episode[key], recovered[key]), key)

    def test_masked_mean_per_view_and_text(self):
        hidden = torch.arange(10.).view(1, 10, 1)
        mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0]])
        torch.testing.assert_close(pool_prefix(hidden, mask, 4), torch.tensor([[.5, 2.5, 4.5, 6.5]]))
        mask[0, 2:4] = 0
        with self.assertRaises(ValueError):
            pool_prefix(hidden, mask, 4)

    def test_exact_control_steps_including_terminal(self):
        cfg = Outcome(750, 750)
        for n in (1, 49, 50, 51, 100, 101, 699, 750):
            for success in (True, False):
                r = -torch.ones(n)
                r[-1] = 0 if success else -750
                blocks = torch.stack([part.sum() for part in r.split(50)])
                self.assertEqual(cfg.episode_return(n, success), int(r.sum()))
                torch.testing.assert_close(cfg.reward(n, success), blocks)
                target = r.flip(0).cumsum(0).flip(0)[::50] / 1499
                torch.testing.assert_close(cfg.targets(n, success), target)
                torch.testing.assert_close(cfg.advantage(n, success, target), torch.zeros_like(target))
        self.assertLess(cfg.targets(1, False)[0], cfg.targets(750, True)[0])

    def test_terminal_never_bootstraps(self):
        cfg = Outcome(750, 750)
        v = torch.tensor([-.4, -.3])
        a = cfg.advantage(51, False, v)
        torch.testing.assert_close(a, torch.tensor([.1-50/1499, .3-750/1499]))
        with self.assertRaises(ValueError):
            cfg.advantage(50, True, v)

    def test_threshold_is_calibrated_on_rollouts_only(self):
        scores = torch.tensor([0., 1., 2., 3., 4., 10., -10.])
        fresh = torch.arange(7) < 5
        takeover = torch.arange(7) == 6
        pos, cutoff = indicators(scores, fresh, takeover)
        self.assertAlmostEqual(cutoff, 2.4, places=5)
        self.assertEqual(pos.tolist(), [False, False, False, True, True, True, True])
        with self.assertRaises(ValueError):
            indicators(scores, fresh, fresh)

    def test_distributional_targets_and_expectation(self):
        model = DistributionalValue(4).eval()
        features = torch.zeros(3, 4)
        self.assertEqual(len(model.atoms), 201)
        y = torch.tensor([-1., -.5, 0.])
        torch.testing.assert_close(model.loss(features, y),
                                   torch.nn.functional.cross_entropy(model.head(features), torch.tensor([0, 100, 200])))
        self.assertTrue(((model(features) >= -1) & (model(features) <= 0)).all())

    def test_fit_ignores_dense_environment_scores_and_relabels_all_data(self):
        task = Outcome(100, 100)
        def block(i):
            return dict(rows=[dict(seed=i, steps=100, success=i == 0, demo=i == 0)],
                        vision=torch.arange(6).view(2, 3) + i, q=torch.zeros(2, 16))
        demo, old, new = map(block, range(3))
        pre, init = fit_value([demo], task, epochs=1)
        self.assertTrue(init["positive"].all())
        self.assertIsNone(init["threshold"])
        _, labels = fit_value([demo, old, new], task, initial=pre, epochs=1)
        self.assertEqual(labels["threshold"], torch.quantile(labels["advantage"][-2:], .6).item())
        torch.testing.assert_close(labels["target"], torch.tensor([-99., -49., -199., -149., -199., -149.])/199)
        new["rows"][0].update(scores={"grip": 10000}, reward=10000)
        _, again = fit_value([demo, old, new], task, initial=pre, epochs=1)
        for k in ("value", "target", "advantage", "positive"):
            torch.testing.assert_close(again[k], labels[k])
        with self.assertRaises(ValueError):
            fit_value([demo, new, new], task, initial=pre, epochs=1)

    def test_branch_dropout_preserves_indices_and_labels(self):
        pos = torch.tensor([True, False, False, True])
        idx, code = next(policy_batches(pos, 1, 4, seed=8, dropout=0))
        self.assertEqual(code, pos[idx].int().tolist())
        self.assertEqual(next(policy_batches(pos, 1, 4, seed=8, dropout=1)), (idx, [2]*4))
        _, init = next(policy_batches(torch.ones_like(pos), 1, 4, seed=8, initial=True))
        self.assertEqual(init, [1]*4)

    def test_command_alignment_and_short_tail(self):
        task = Outcome(100, 100)
        norm = torch.zeros(16), torch.zeros(16), torch.ones(16)
        ep = dict(images=torch.arange(6), states=torch.arange(6)[:, None].expand(6, 16),
                  commands=torch.arange(51).reshape(51, 1).expand(51, 16).float()/100,
                  targets=torch.zeros(51, 16), ticks=torch.arange(0, 60, 10))
        b, rgb = pack_episodes([(1, False, 51, ep)], norm, task, demo=False)
        self.assertEqual(rgb.tolist(), [0, 5])
        self.assertEqual(b["q"][:, 0].tolist(), [0, 5])
        self.assertEqual(b["valid"].sum(1).tolist(), [50, 1])
        self.assertAlmostEqual(b["actions"][1, 0, 0].item(), 0., places=5)
        self.assertFalse(b["actions"][1, 1:].any())
        ep["ticks"][-1] = 49
        with self.assertRaises(ValueError):
            pack_episodes([(1, False, 51, ep)], norm, task, demo=False)

    def test_native_flow_and_reset(self):
        class TinyExpert(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.llm_expert = torch.nn.Module()
                self.llm_expert.layers = torch.nn.ModuleList([torch.nn.Identity()])
                self.action_out_proj = torch.nn.Linear(1, 32, bias=False)
                self.vision = torch.nn.Linear(1, 1)

            def sample_time(self, n, device):
                return torch.full((n,), .5, device=device)

            def sample_noise(self, shape, device):
                return torch.zeros(shape, device=device)

            def denoise_step(self, q, mask, cache, x, t):
                return self.action_out_proj(torch.ones_like(x[..., :1]))

        model = TinyExpert()
        model.action_out_proj.weight.data.zero_()
        base = {"action_out_proj.weight": model.action_out_proj.weight.detach().clone()}
        frozen = model.vision.weight.detach().clone()
        b = dict(q=torch.zeros(1, 16), bank=torch.zeros(3, 1, 2, 1, 3, 1),
                 pad=torch.ones(3, 1, 3, dtype=torch.bool), states=torch.zeros(1, 16),
                 actions=torch.ones(1, 2, 32), valid=torch.tensor([[True, False]]))
        b["actions"][0, 1] = 100
        b["actions"][:, :, 16:] = 100
        loss = flow_matching(model, b["bank"][1], b["states"], b["pad"][1], b["actions"], b["valid"])
        self.assertAlmostEqual(loss.item(), 1.)
        logs = []
        for _ in range(2):
            opt = fit_policy(model, base, [b], torch.tensor([True]), updates=1,
                             batch=1, lr=.01, seed=5, log=logs.append)
            self.assertEqual(int(opt.state[model.action_out_proj.weight]["step"]), 1)
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            self.assertTrue(torch.equal(frozen, model.vision.weight))
            self.assertFalse(torch.equal(base["action_out_proj.weight"], model.action_out_proj.weight))
        self.assertEqual(logs[0], logs[1])


if __name__ == "__main__":
    unittest.main()
