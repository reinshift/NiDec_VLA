"""Load deployment settings and point to the training artifact directory."""

from pathlib import Path

import yaml

from training.recipe import ACTION_DIM, CAMERAS, POLICY_CHANNELS


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/deployment.yaml"
CAMERA_NAMES = tuple(name.removeprefix("observation.images.") for name in CAMERAS)


def load_config(path):
    """Load the YAML and resolve paths relative to its directory.

    Args:
        path: Deployment configuration file.

    Returns:
        Deployment settings with absolute run and simulation paths.
    """
    path = Path(path).expanduser().resolve()
    config = yaml.safe_load(path.read_text())
    config["policy"]["run_dir"] = str((path.parent / Path(config["policy"]["run_dir"]).expanduser()).resolve())
    for key in ("grasp_config", "output_dir"):
        config["simulation"][key] = str((path.parent / Path(config["simulation"][key]).expanduser()).resolve())
    client = config["client"]
    for key in ("action_hz", "execute_steps", "max_steps"):
        if type(client[key]) is not int or client[key] < 1:
            raise ValueError(f"client.{key} must be a positive integer")
    if client["timeout_s"] <= 0 or not client["instruction"].strip():
        raise ValueError("A positive timeout and nonempty task instruction are required")
    return config
