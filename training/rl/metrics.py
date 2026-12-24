"""Separate autonomous grasp metrics from simulated expert outcomes."""

from statistics import fmean, median


def summarize(rows):
    """Report the reset that actually ran, including fallback after an IK error."""
    values = {"RL/reward": fmean(r["return"] for r in rows),
              "RL/success_rate": fmean(r["success"] for r in rows),
              "RL/episode_steps": fmean(r["steps"] for r in rows),
              "RL/assistance_rate": fmean(r["stage"] != "normal" for r in rows),
              "RL/timeout_rate": fmean(r["reason"] == "timeout" for r in rows)}
    for stage in ("normal", "approach", "aligned"):
        group = [r for r in rows if r["stage"] == stage]
        if not group:
            continue
        closes = [r["first_close"] for r in group if r["first_close"] is not None]
        metrics = dict(episodes=len(group), reward=fmean(r["return"] for r in group),
                       success_rate=fmean(r["success"] for r in group),
                       grip_rate=fmean(r["scores"]["grip"] > 0 for r in group),
                       aligned_rate=fmean(r["aligned"] for r in group),
                       closest_mm=median(r["closest"]*1000 for r in group),
                       no_close_rate=1-len(closes)/len(group))
        if closes:
            metrics.update(first_close_mm=median(c[1] for c in closes), first_close_deg=median(c[2] for c in closes))
        for name in ("both_closed_rate", "empty_close_rate", "lift_rate"):
            metrics[name] = fmean(r["jaws"][name] for r in group)
        values.update({f"{stage}/{k}": v for k, v in metrics.items()})
    for name in rows[0]["jaws"]:
        required = {"close_gap_ms": "both_closed_rate", "peak_rim_drift_mm": "stable_grip_rate"}.get(name)
        data = [r["jaws"][name] for r in rows if not required or r["jaws"][required]]
        if data:
            values[f"jaw/{name}"] = fmean(data)
    for name in set().union(*(r["scores"] for r in rows)):
        values[f"reward/{name}"] = fmean(r["scores"].get(name, 0.) for r in rows)
    return values
