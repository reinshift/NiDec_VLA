"""Isaac Lab observations and verified expert replay."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf

from .environment import ToteEnv


def make_env(settings, deploy, output):
    n = settings["isaaclab"]["num_envs"]
    params = {k: settings[k] for k in ("isaaclab", "seed", "isaac_python", "reward", "expert_reset", "deployment")}
    params.update(output=str(output), instruction=deploy["client"]["instruction"])
    cfg = OmegaConf.create(dict(auto_reset=False, ignore_terminations=False, init_params=params))
    return ToteEnv(cfg, n, 0, 1, None)


def images(batch):
    """Match the centered PIL pad in the 20k SFT recipe before storing uint8."""
    views = np.concatenate([batch["main_images"][:, None], batch["wrist_images"]], axis=1)
    n, cameras, h, w, _ = views.shape
    ratio = max(w, h) / 224
    x, y = int(w/ratio), int(h/ratio)
    result = np.zeros((n, cameras, 224, 224, 3), dtype=np.uint8)
    left, top = (224-x)//2, (224-y)//2
    for i, group in enumerate(views):
        for j, frame in enumerate(group):
            result[i, j, top:top+y, left:left+x] = Image.fromarray(frame).resize((x, y), Image.Resampling.BILINEAR)
    return result


def write_row(path, row):
    with Path(path).open("a") as stream:
        print(json.dumps(row, default=lambda x: x.item(), allow_nan=False), file=stream)


def collect(env, starts, actor, chunks, save=True):
    """Ask for one full request per slot. Never insert post-terminal padding."""
    _, batch = env._exchange(starts)
    observations, actions, rewards, ends, targets = [], [], [], [], []
    for i in range(chunks + 1):
        obs = dict(images=images(batch), states=batch["states"], evidence=batch["evidence"])
        if save:
            observations.append(obs)
        if i == chunks or all(r["reason"] for r in batch["rows"]):
            break
        request = np.ascontiguousarray(actor(obs, i), dtype=np.float32)
        if not np.isfinite(request).all():
            raise ValueError("Non-finite action")
        _, batch = env._exchange(request)
        actions.append(request)
        rewards.append(batch["rewards"])
        targets.append(batch["targets"])
        ends.append(batch["terminated"] | batch["truncated"])
    episodes = []
    for slot, row in enumerate(batch["rows"]):
        if not save:
            continue
        end = np.stack([e[slot] for e in ends])
        count = int(end.any(1).argmax()) + 1 if end.any() else len(end)
        data = {k: np.stack([o[k][slot] for o in observations[:count+1]]) for k in obs}
        for key, seq in (("actions", actions), ("targets", targets), ("rewards", rewards)):
            data[key] = np.stack([x[slot] for x in seq[:count]])
        data["done"] = end[:count].any(1)
        data["valid"] = np.arange(data["rewards"].size).reshape(data["rewards"].shape) < row["steps"]
        data["rewards"][~data["valid"]] = 0.
        episodes.append({k: torch.from_numpy(v) for k, v in data.items()})
    return batch["rows"], episodes


def replay_contract(settings, deploy):
    """A demo's scalar rewards and terminal boundaries are specific to this task."""
    from hashlib import sha256

    client, sim = deploy["client"], deploy["simulation"]
    return dict(version=1, reward=settings["reward"], action_hz=client["action_hz"],
                chunk=client["execute_steps"], max_steps=client["max_steps"], rack=sim["rack_design"],
                grasp_sha256=sha256(Path(sim["grasp_config"]).read_bytes()).hexdigest())
