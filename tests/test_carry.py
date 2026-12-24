"""Regression checks for full policy-controlled carry and RL supervision."""
import unittest

import numpy as np
import yaml

from deployment.config import ROOT
from training.rl.carry import placements
from training.rl.reward import PolicyHold


class TestPolicyHold(unittest.TestCase):
    def setUp(self):
        config = yaml.safe_load((ROOT / 'configs/auto_grasp.yaml').read_text())
        self.hold = PolicyHold(config, 120)
        self.pose = np.array([0., 0., .58, 0., 0., 0., 1.])
        self.rim = np.zeros((2, 3))

    def tick(self, ready=True):
        return self.hold.tick(ready, self.pose, self.rim, .012, 2.)

    def test_five_consecutive_seconds(self):
        for _ in range(600):
            self.assertFalse(self.tick())
        self.assertFalse(self.tick(False))
        for _ in range(600):
            self.assertFalse(self.tick())
        self.assertTrue(self.tick())
        self.assertEqual(self.hold.duration, 600)
        self.assertEqual(self.hold.stats['min_clearance_m'], .012)

    def test_slip_and_height_changes_restart_the_clock(self):
        self.tick()
        self.tick()
        self.rim[1, 0] += .009
        self.assertFalse(self.tick())
        self.assertEqual(self.hold.duration, 0)
        self.tick()
        self.pose[2] -= .016
        self.tick()
        self.assertEqual(self.hold.duration, 0)
        self.tick()
        self.pose[3:] = [0., 0., np.sin(.04), np.cos(.04)]
        self.tick()
        self.assertEqual(self.hold.duration, 0)


class TestCarryPolicy(unittest.TestCase):
    def test_no_privileged_resets(self):
        specs = placements(15, 4, True)
        self.assertEqual([s['seed'] for s in specs], [15, 16, 17, 18])
        self.assertTrue(all(s['stage'] == 'normal' and 'record' not in s for s in specs))
        self.assertLessEqual(specs[0]['placement']['docking_standoff_range_m'][1], .65)
        self.assertGreaterEqual(specs[1]['placement']['docking_standoff_range_m'][0], .71)
