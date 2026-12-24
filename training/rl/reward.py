"""Physical progress rewards evaluated at the simulation frequency."""

from collections import deque
import math

import numpy as np
from scipy.spatial.transform import Rotation


class PolicyHold:
    """Verify consecutive free-air ticks while the policy keeps driving both arms."""

    def __init__(self, grasp, hz):
        self.hz = hz
        self.required = round(grasp["planning"]["hold_s"] * hz)
        self.limits = grasp["verification"]
        self.anchor = None
        self.longest = self.duration = 0
        self.stats = {}

    def tick(self, ready, pose, relative, clearance, tilt):
        if not ready:
            self.anchor = None
            self.duration = 0
            return False
        if self.anchor is not None:
            initial, rim = self.anchor
            drift = float(np.linalg.norm(pose[:3] - initial[:3]))
            slip = float(np.linalg.norm(relative - rim, axis=1).max())
            angle = float(np.rad2deg((Rotation.from_quat(initial[3:]).inv()
                                      * Rotation.from_quat(pose[3:])).magnitude()))
            if (drift > self.limits["maximum_hold_drift_m"]
                    or slip > self.limits["maximum_relative_drift_m"]
                    or angle > self.limits["maximum_hold_rotation_deg"]):
                self.anchor = None
        if self.anchor is None:
            self.anchor = pose.copy(), relative.copy()
            self.duration = 0
            drift = slip = angle = 0.
            self.stats = dict(min_z_m=float(pose[2]), max_z_m=float(pose[2]), min_clearance_m=clearance,
                              max_tilt_deg=tilt, drift_m=0., slip_m=0., rotation_deg=0.)
        else:
            self.duration += 1
        self.longest = max(self.duration, self.longest)
        s = self.stats
        s.update(min_z_m=min(s["min_z_m"], float(pose[2])), max_z_m=max(s["max_z_m"], float(pose[2])),
                 min_clearance_m=min(s["min_clearance_m"], clearance), max_tilt_deg=max(s["max_tilt_deg"], tilt),
                 drift_m=max(s["drift_m"], drift), slip_m=max(s["slip_m"], slip),
                 rotation_deg=max(s["rotation_deg"], angle))
        return self.duration >= self.required


class GraspReward:
    """Track simultaneous rim contact and pay each improvement only once."""

    def __init__(self, config, grasp, hz, jaw_limits, initial_tilt):
        self.cfg = config
        self.plan = grasp["planning"]
        self.limits = grasp["verification"]
        self.initial_tilt = initial_tilt
        self.window = round(hz * self.plan["clamp_stable_s"])
        self.required = math.ceil(self.window * config["contact_fraction"])
        self.contacts = deque(maxlen=self.window)
        self.positions = deque(maxlen=self.window)
        self.lower = jaw_limits[:, 0] + config["clamp_open_margin_m"]
        self.upper = jaw_limits[:, 1] - config["clamp_closed_margin_m"]
        self.scores = dict.fromkeys(config["weights"], 0.)
        self.approach_cost = config.get("approach_cost_per_s", 0.) / hz
        if not math.isfinite(self.approach_cost) or self.approach_cost < 0:
            raise ValueError("approach_cost_per_s must be finite and non-negative")
        self.scores["approach_time"] = 0.
        self.rim_at_grip = None
        self.peak_drift = 0.
        self.stable_progress = 0.
        self.drift_scale = config.get("stability_drift_m", self.limits["maximum_relative_drift_m"])
        travel = sum(config["weights"][key] for key in ("lift", "withdraw", "level"))
        if not math.isfinite(self.drift_scale) or self.drift_scale <= 0 or travel <= 0:
            raise ValueError("Positive drift scale and total transport reward required")
        self.stability_per_point = config["weights"].get("stability", 0.) / travel
        self.initial_alignment = 0.
        self.clear0 = None
        self.done = None
        self.ready = False

    @property
    def total(self):
        """Return the cumulative undiscounted score."""
        return sum(self.scores.values())

    def _progress(self, key, fraction):
        points = self.cfg["weights"][key] * min(1., max(0., fraction))
        gain = max(0., points - self.scores[key])
        self.scores[key] += gain
        # Integrate over new progress, never elapsed time or repeated motion.
        if (gain and key in ("lift", "withdraw", "level") and self.stability_per_point
                and self.rim_at_grip is not None):
            contact_ratio = sum(self.contacts) / self.window
            self.stable_progress += gain * self.stability_per_point * contact_ratio
            self._score_stability()

    def _score_stability(self):
        """Discount accrued stability on slip, without paying for recovery oscillations."""
        if self.stability_per_point:
            self.scores["stability"] = self.stable_progress * math.exp(-(self.peak_drift / self.drift_scale) ** 2)

    def fail(self, reason):
        """End an unsafe trajectory and record its penalty once."""
        self.scores[reason] = self.cfg["penalties"][reason]
        self.done = reason

    def contact(self, bilateral, rim_points=None):
        """Maintain the rolling simultaneous-contact gate, including during hold."""
        if self.done:
            return
        self.contacts.append(bilateral)
        if self.rim_at_grip is not None and rim_points is not None:
            drift = float(np.linalg.norm(rim_points - self.rim_at_grip, axis=1).max())
            if drift > self.peak_drift:
                self.peak_drift = drift
                self._score_stability()
        if self.scores["grip"] and sum(self.contacts) < self.required:
            self.stable_progress = 0.
            self._score_stability()
            self.fail("lost_contact")

    def alignment(self, distance, angle):
        """Return alignment progress, including any achieved before handover."""
        if distance <= self.cfg["align_m"] and angle <= self.cfg["align_deg"]:
            return 1.
        scales = self.cfg["scales_m_deg"]
        return sum(math.exp(-((distance / d)**2 + (angle / a)**2)) for d, a in scales) / len(scales)

    def update(self, distance, angle, bilateral, jaws, lift, clearance, tilt, penetration, external,
               rim_points=None):
        """Evaluate one physical step using SI lengths and degrees.

        Args:
            distance: Larger of the two tool position errors in the box frame.
            angle: Larger orientation error relative to the grasp target.
            bilateral: Both fixed fingers and both slides contact the rim.
            jaws: Two measured jaw displacements in metres.
            lift: Displacement along the initial shelf normal.
            clearance: Minimum clearance across all box corners.
            tilt: Angle of the tote normal from world up.
            penetration: Maximum robot penetration into the rack.
            external: Whether the tote has non-robot contact.
            rim_points: Left and right rim points in their tool frames, in metres.
                Legacy traces without this measurement earn no stability bonus.
        """
        if self.done:
            return
        # Only real policy ticks count. Expert reset, terminal padding and the
        # automatic hold never call update on an active, ungripped episode.
        if not self.scores["grip"]:
            self.scores["approach_time"] -= self.approach_cost
        if penetration > self.limits["maximum_rack_penetration_m"]:
            return self.fail("rack_penetration")
        self.contact(bilateral, rim_points)
        if self.done:
            return
        if not self.scores["grip"]:
            aligned = distance <= self.cfg["align_m"] and angle <= self.cfg["align_deg"]
            self._progress("align", self.alignment(distance, angle) - self.initial_alignment)
            if not bilateral and np.all(jaws >= self.upper):
                self.scores["empty_close"] = self.cfg["penalties"]["empty_close"]
            if lift >= self.cfg["unsupported_lift_m"]:
                return self.fail("unsupported_lift")
            self.positions.append(jaws.copy())
            if not (aligned and bilateral and len(self.positions) == self.window
                    and sum(self.contacts) >= self.required and np.all(jaws > self.lower)
                    and np.all(jaws < self.upper)
                    and np.ptp(self.positions, axis=0).max() <= self.plan["clamp_stable_travel_m"]):
                return
            self._progress("grip", 1.)
            if rim_points is not None:
                self.rim_at_grip = rim_points.copy()
        self.ready = False
        if not bilateral or external:
            return
        if self.clear0 is None:
            target = self.limits["minimum_lift_m"]
            self._progress("lift", lift / target)
            if lift < target:
                return
            self.clear0 = clearance
        edge = self.limits["minimum_withdrawn_clearance_m"]
        limit = self.limits["maximum_carry_tilt_deg"]
        progress = 1. if clearance >= edge else max(0., (clearance-self.clear0) / max(edge-self.clear0, 1e-6))
        level = (self.initial_tilt - tilt) / max(self.initial_tilt - limit, 1e-6)
        self._progress("withdraw", progress)
        self._progress("level", progress * (1. if tilt <= limit else level))
        self.ready = clearance >= edge and tilt <= limit

    def finish(self, verified):
        """Award the terminal bonus only after a verified free-air hold."""
        if self.done:
            return
        if verified and self.ready and "empty_close" not in self.scores:
            self._progress("hold", 1.)
            self.done = "success"
        else:
            self.done = "hold_failed"
