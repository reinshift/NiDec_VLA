"""CPU checks for physical verification and transitions from expert starts."""

from pathlib import Path
import unittest

import numpy as np
import yaml

from training.rl.metrics import summarize
from training.rl.reward import GraspReward

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/fluxvla/rl.yaml").read_text())


class ExplorationTest(unittest.TestCase):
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
        def sample(stage, success):
            jaws = dict(both_closed_rate=success, close_gap_ms=25.*success, stable_grip_rate=success,
                        empty_close_rate=0., lift_rate=success, peak_rim_drift_mm=5.*success)
            return dict(stage=stage, success=success, steps=300, reason="success" if success else "timeout",
                        closest=.004 if success else .064, first_close=None, aligned=success, jaws=jaws,
                        scores=dict(grip=3*success, approach_time=-.16, stability=.75),
                        **{"return": 1 + 22*success})
        row = summarize([sample("aligned", 1.), sample("normal", 0.)])
        self.assertEqual(row["normal/success_rate"], 0)
        self.assertEqual(row["normal/closest_mm"], 64.)
        self.assertEqual(row["aligned/closest_mm"], 4.)
        self.assertEqual(row["normal/both_closed_rate"], 0.)
        self.assertEqual(row["aligned/both_closed_rate"], 1.)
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
