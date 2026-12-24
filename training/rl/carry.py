"""Full-task autonomous rollouts. No simulator state crosses the policy boundary."""

import numpy as np
import torch

from .policy import CHUNK
from .replay import images, write_row


def placements(first, count, stress=False):
    specs = [dict(stage="normal", seed=i) for i in range(first, first + count)]
    if stress:
        for spec in specs:
            spec["placement"] = dict(box_x_jitter_m=.075, base_x_jitter_m=.085,
                                     base_yaw_jitter_deg=8.5, box_depth_range_m=[.1655, .1855],
                                     docking_standoff_range_m=[.639, .65] if spec["seed"] % 2 else [.71, .721])
    return specs


def rollout(env, actor, starts, output, *, records=None, preview=False, execute=CHUNK):
    """One complete batch. Never carry unexecuted predictions across resets."""
    if execute not in range(CHUNK, 51, CHUNK):
        raise ValueError("The execution window must be a whole number of simulator chunks")
    if any(s["stage"] != "normal" or "record" in s for s in starts):
        raise ValueError("Only independently sampled normal docking starts are allowed")
    _, batch = env._exchange(starts)
    seed = starts[0]["seed"]
    rng = torch.Generator(device=actor.device).manual_seed(seed)
    frames, samples, trace, pending = [], [], [], []
    for k in range(75):
        rgb = torch.from_numpy(images(batch))
        q = torch.from_numpy(batch["states"])
        if execute == CHUNK:
            command = actor.predict(rgb, q, rng)
        else:
            if not pending:
                prediction = actor.predict(rgb, q, rng, execute=execute)
                if prediction.shape != (len(starts), execute, 16):
                    raise ValueError("Incomplete native action window")
                pending = list(prediction.split(CHUNK, dim=1))
            command = pending.pop(0)
        if not torch.isfinite(command).all():
            raise ValueError("Non-finite policy output")
        if preview:
            frames.append(batch["main_images"].copy())
        _, batch = env._exchange(np.ascontiguousarray(command.numpy(), dtype=np.float32))
        if records is not None:
            samples.append((rgb, q, batch["targets"], batch["rewards"], command))
        trace.append([dict(step=r["steps"], error_mm=max(np.linalg.norm(r["tool_delta_mm"], axis=1)),
                           tilt=r["policy_hold"]["tilt_deg"], clearance=r["policy_hold"]["clearance_m"],
                           level_s=r["policy_hold"]["hold_s"], z=r["box_pose"][2],
                           grip=r["scores"]["grip"], lift=r["scores"]["lift"], reason=r["reason"])
                      for r in batch["rows"]])
        if all(r["reason"] for r in batch["rows"]):
            break
    for i, (row, spec) in enumerate(zip(batch["rows"], starts, strict=True)):
        if row["stage"] != "normal" or row["seed"] != spec["seed"] or not row["reason"]:
            raise ValueError("Invalid rollout boundary")
        count = (row["steps"] + CHUNK - 1) // CHUNK
        write_row(output/"trace.jsonl", dict(seed=row["seed"], samples=[r[i] for r in trace[:count]]))
        if records is not None:
            parts = samples[:count]
            n = row["steps"]
            episode = {key: torch.stack([torch.as_tensor(x[i]) for x in col])
                       for key, col in zip(("images", "states", "targets", "rewards", "commands"),
                                           zip(*parts, strict=True), strict=True)}
            if abs(episode.pop("rewards").flatten()[:n].sum().item() - row["return"]) > 1e-3:
                raise ValueError("Inconsistent trajectory rewards")
            for key in ("commands", "targets"):
                episode[key] = episode[key].reshape(-1, 16)[:n]
            episode["ticks"] = torch.arange(0, n, CHUNK)
            records.append((dict(row, start=spec, kind="native" if row["success"] else "failure",
                                 obs_stride=CHUNK), episode))
        write_row(output/"episodes.jsonl", dict(row, start=spec))
        print(row["seed"], row["reason"], row["steps"], "closest", round(1000*row["closest"], 2),
              "grip", int(row["scores"]["grip"] > 0), "lift", round(row["peak_lift"], 3),
              "hold", round(row["policy_hold"]["longest_s"], 3), "return", round(row["return"], 3), flush=True)
    if preview:
        np.savez_compressed(output/f"frames-{seed}.npz", images=np.stack(frames))
    return batch["rows"]
