"""Serve a trained NiDec PI0.5 checkpoint with FluxVLA's native ZMQ server."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from .config import ACTION_DIM, CAMERA_NAMES, DEFAULT_CONFIG, load_config


def inference_recipe(run_dir):
    """Derive the serving pipeline from the exact training run configuration.

    Args:
        run_dir: Training directory containing config and training statistics.

    Returns:
        Model, observation dataset, and action denormalization configurations.
    """
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "fluxvla_config.json").read_text())
    model = deepcopy(config["model"])
    if model["ori_action_dim"] != ACTION_DIM or model["loss_action_dim"] != ACTION_DIM:
        raise ValueError(f"Expected a NiDec checkpoint trained on {ACTION_DIM} action channels")
    model["pretrained_name_or_path"] = None
    training_dataset = config["train_dataloader"]["dataset"]
    source = training_dataset["datasets"][0]
    stats_path = run_dir / "dataset_statistics.json"
    stats = json.loads(stats_path.read_text())
    statistic_name = training_dataset.get("statistic_name", "private")
    for key in ("proprio", "action"):
        if len(stats[statistic_name][key]["q01"]) != ACTION_DIM:
            raise ValueError(f"Normalization statistics for {key} do not match the policy dimensions")

    transforms = []
    relative = None
    normalize = None
    for transform in source["transforms"]:
        kind = transform["type"]
        if kind == "RelativeActions":
            relative = transform
        elif kind not in ("ProcessNiDecLeRobotVideo", "OpenPIImageAugment"):
            transform = deepcopy(transform)
            if kind == "NormalizeStatesAndActions":
                normalize = transform
            if kind == "ProcessPrompts" and (run_dir / "tokenizer/tokenizer_config.json").is_file():
                transform["tokenizer"]["model_path"] = str(run_dir / "tokenizer")
            transforms.append(transform)
    if relative is None or normalize is None or len(relative["mask"]) != ACTION_DIM:
        raise ValueError("Training recipe must define the NiDec relative-action and normalization transforms")
    dataset = dict(type="PrivateInferenceDataset", norm_stats=str(stats_path),
                   img_keys=list(CAMERA_NAMES), transforms=transforms,
                   statistic_name=statistic_name, model_path=str(run_dir), inject_model_path=False)
    denormalize = dict(type="DenormalizeDeltaAction", norm_stats=str(stats_path),
                       action_dim=ACTION_DIM, delta_action_mask=relative["mask"],
                       norm_type=normalize.get("action_norm_type", normalize.get("norm_type", "quantile")),
                       statistic_name=statistic_name, normalize_gripper_action=False,
                       invert_gripper_action=False)
    return model, dataset, denormalize


def build_model(model_cfg, checkpoint):
    """Load a FluxVLA checkpoint or its best RL action expert on the SFT base.

    Args:
        model_cfg: The model configuration saved by the training run.
        checkpoint: Path to the selected safetensors checkpoint.

    Returns:
        FluxVLA model with the trained weights loaded.
    """
    from fluxvla.engines import build_vla_from_cfg
    from fluxvla.engines.runners.serving.serving_runner import load_checkpoint
    from fluxvla.engines.utils.torch_utils import configure_inference_attention_defaults
    from safetensors.torch import load_file
    from training.rl.best import base_digest, policy_metadata

    configure_inference_attention_defaults()
    checkpoint = Path(checkpoint)
    record = policy_metadata(checkpoint) if checkpoint.suffix == ".safetensors" else None
    base = Path(record["base_checkpoint"]) if record else checkpoint
    if record and base_digest(base) != record["sha256"]:
        raise ValueError(f"Best RL policy requires its original SFT checkpoint: {base}")
    model = build_vla_from_cfg(model_cfg)
    if record:
        model.float()
    load_checkpoint(model, base, name_mapping=model_cfg.get("name_mapping"))
    if record:
        mismatch = model.load_state_dict(load_file(checkpoint), strict=False)
        if mismatch.unexpected_keys:
            raise ValueError(f"Unknown RL parameters: {mismatch.unexpected_keys}")
        model.recap_positive = record.get("advantage") == "positive"
    return model


def main():
    """Select a run and checkpoint, then start the native policy server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-dir", type=Path, help="Override the training run directory")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint filename or absolute path")
    parser.add_argument("--check", action="store_true", help="Check deployment config and checkpoint paths")
    args = parser.parse_args()
    config = load_config(args.config)
    run_dir = Path(args.run_dir or config["policy"]["run_dir"]).expanduser().resolve()
    checkpoint = Path(args.checkpoint or config["policy"]["checkpoint"]).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = run_dir / "checkpoints" / checkpoint
    if not checkpoint.is_file() or checkpoint.suffix != ".safetensors":
        parser.error(f"Expected a saved model safetensors checkpoint: {checkpoint}")
    model_cfg, dataset_cfg, denorm_cfg = inference_recipe(run_dir)
    print(f"Policy: {checkpoint}\nAction chunk: {model_cfg['n_action_steps']} x {ACTION_DIM}", flush=True)
    if args.check:
        return

    import torch
    from fluxvla.engines import build_dataset_from_cfg, build_transform_from_cfg
    from fluxvla.engines.runners.serving.zmq_server import create_server

    settings = config["server"]
    device = torch.device(settings["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("FluxVLA's PrivateInferenceDataset requires a CUDA device")
    torch.cuda.set_device(device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[settings["dtype"]]
    model = build_model(model_cfg, checkpoint)
    model.norm_stats = json.loads(Path(dataset_cfg["norm_stats"]).read_text())
    # The upstream server uses autocast while retaining FP32 model parameters.
    # PI0.5's FP32 SigLIP stem explicitly disables autocast for patch embeddings.
    dataset = build_dataset_from_cfg(dataset_cfg)
    if getattr(model, "recap_positive", False):
        from training.rl.best import conditioned
        original = dataset

        def dataset(obs):
            return original(dict(obs, task_description=conditioned(obs["task_description"], True)))
    denormalize = build_transform_from_cfg(denorm_cfg)
    server = create_server(vla=model, dataset=dataset, denormalize_action=denormalize,
                           task_suite_name="private", host=settings["host"], port=settings["port"],
                           device=str(device), mixed_precision_dtype=dtype)
    try:
        server.run()
    except KeyboardInterrupt:
        server.close()


if __name__ == "__main__":
    main()
