"""Identify base checkpoints and read legacy deployment metadata."""

from functools import lru_cache
import hashlib
from pathlib import Path

from safetensors import safe_open


@lru_cache(maxsize=1)
def base_digest(path):
    """Identify the SFT weights even when the checkpoint directory is moved."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def policy_metadata(path):
    """Read the compact policy header, returning None for a regular SFT file."""
    with safe_open(path, framework="pt", device="cpu") as weights:
        metadata = weights.metadata() or {}
    return metadata if metadata.get("kind") == "nidec_pi05_expert" else None


def conditioned(instruction, positive):
    """Use the same advantage text for training, simulation and serving."""
    return instruction + ("\nAdvantage: positive" if positive else "\nAdvantage: negative")
