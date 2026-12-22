"""Publish the scored policy and its matching PPO state as one checkpoint."""

from functools import lru_cache
import hashlib
import math
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, mkdtemp

from safetensors import safe_open
from safetensors.torch import save_file


@lru_cache(maxsize=1)
def base_digest(path):
    """Identify the SFT weights even when the checkpoint directory is moved."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def policy_metadata(path):
    """Read the compact PPO header, returning None for a regular SFT file."""
    with safe_open(path, framework="pt", device="cpu") as weights:
        metadata = weights.metadata() or {}
    return metadata if metadata.get("kind") == "nidec_pi05_expert" else None


def save_policy(model, path, base, update, reward):
    """Atomically publish only the action parameters used for inference.

    Args:
        model: Rollout replica that produced the scored trajectories.
        path: Destination on the checkpoint volume.
        base: Frozen SFT checkpoint used by the rollout.
        update: One-based rollout number, matching the logged reward.
        reward: Mean undiscounted return of unassisted episodes in this rollout.
    """
    weights = {name: p.detach().cpu().contiguous() for name, p in model.named_parameters()
               if p.requires_grad and not name.startswith("value_head.")}
    if not weights:
        raise ValueError("No trainable policy parameters in the rollout model")
    metadata = dict(kind="nidec_pi05_expert", base_checkpoint=str(base), sha256=base_digest(base),
                    update=str(update), policy_step=str(update - 1), reward=str(reward),
                    selection_metric="normal/reward")
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=".best-", delete=False) as stream:
        pending = Path(stream.name)
    try:
        save_file(weights, pending, metadata=metadata)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def resolve_resume(path):
    """Resolve best or a periodic checkpoint to RLinf's global_step_N directory."""
    path = Path(path)
    target = path.resolve()
    if target.name == "best.safetensors":
        target = target.parent
    if path.name in ("best", "best.safetensors") or (target / "best.safetensors").is_file():
        if not (target / "actor").is_dir() or not (target / "best.safetensors").is_file():
            raise ValueError(f"{path} has no resumable best state. An old policy export alone "
                             "cannot restore PPO. Use a global_step_N checkpoint.")
        _check_bundle(target)
    return target


def _check_bundle(root):
    """Reject mismatched exports and incomplete DCP snapshots before publication."""
    record = policy_metadata(root / "best.safetensors")
    if not record or root.name != f"global_step_{record['policy_step']}" or (
            int(record["policy_step"]) != int(record["update"]) - 1):
        raise ValueError(f"Best policy and training step do not match in {root}")
    actor = root / "actor"
    if not (actor / "base.json").is_file() or not (actor / "trainable_dcp" / ".metadata").is_file():
        raise ValueError(f"Incomplete best training state in {actor}")
    return record


def _link_or_copy(source, destination):
    """Share immutable checkpoint files when both runs use the same volume."""
    try:
        Path(destination).hardlink_to(source)
    except OSError:
        shutil.copyfile(source, destination)


class BestPolicy:
    """Keep a single resumable record for the highest unassisted mean return."""

    def __init__(self, actor, rollout, directory, resume=None):
        self.actor = actor
        self.rollout = rollout
        self.directory = Path(directory)
        self.best = self.directory / "best"
        self.path = self.directory / "best.safetensors"
        self.reward = -math.inf
        self.update = 0
        self._published = None
        if resume:
            self._inherit(resolve_resume(resume))

    def _inherit(self, resume):
        """Carry over an eligible winner without tying its lifetime to the parent."""
        direct = (resume / self.path.name).is_file()
        previous = resume if direct else (resume.parent / "best").resolve()
        if not (previous / self.path.name).is_file():
            return
        record = _check_bundle(previous)
        if record.get("selection_metric") != "normal/reward":
            return
        # A periodic checkpoint must not inherit a later rollout's score.
        update = int(record["update"])
        if not direct and update > int(resume.name.removeprefix("global_step_")):
            return
        self._publish(update, float(record["reward"]), previous)

    def _publish(self, update, reward, previous=None):
        """Switch both public paths only after all workers have finished writing."""
        step = update - 1
        stage = Path(mkdtemp(prefix=".best-", dir=self.directory))
        root = stage / f"global_step_{step}"
        try:
            if previous is None:
                actor = root / "actor"
                actor.mkdir(parents=True)
                self.actor.save_checkpoint(str(actor), step).wait()
                self.rollout.save_best_policy(str(root / self.path.name), update, reward).wait()
            else:
                shutil.copytree(previous, root, copy_function=_link_or_copy)
            _check_bundle(root)
            # Both links are relative so moving the run preserves --resume and inference.
            if self._published is None:
                self.path.symlink_to(Path("best") / self.path.name)
            pending = stage / "current"
            pending.symlink_to(root.relative_to(self.directory), target_is_directory=True)
            pending.replace(self.best)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            if self._published is None and self.path.is_symlink() and not self.best.exists():
                self.path.unlink()
            raise
        old, self._published = self._published, stage
        self.reward, self.update = reward, update
        if old:
            shutil.rmtree(old)

    def consider(self, reward, update):
        """Save the winner before PPO can change its weights or optimizer moments."""
        if math.isfinite(reward) and reward > self.reward:
            self._publish(update, reward)
            print(f"Best policy: rollout {update}, normal/reward {reward:.5f}, {self.best}", flush=True)
        return {"RL/best_reward": self.reward, "RL/best_update": self.update}
