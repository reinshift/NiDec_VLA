"""Adapt the upstream Tron2 PI0.5 recipe to the NiDec transfer dataset."""

from copy import deepcopy
from pathlib import Path
import runpy


CAMERAS = tuple(f"observation.images.{camera}" for camera in (
    "cam_high", "cam_left_wrist", "cam_right_wrist",
))
ARM_AXES = ("proximal_pitch", "proximal_roll", "proximal_yaw", "elbow",
            "wrist_yaw", "wrist_pitch", "wrist_roll")
POLICY_CHANNELS = (
    *(f"{axis}_L_Joint" for axis in ARM_AXES), "left_gripper",
    *(f"{axis}_R_Joint" for axis in ARM_AXES), "right_gripper",
)
ACTION_DIM = len(POLICY_CHANNELS)
SOURCE_ACTION_DIM = 21
UPSTREAM_RECIPE = Path("configs/pi05/pi05_paligemma_tron2_full_finetune.py")
LORA_RECIPE = Path("configs/pi05/pi05_paligemma_libero_10_lora_finetune.py")


def action_window_start(has_pauses):
    """The simulator snapshots after applying the current command.

    For an uninterrupted recording the next row carries the first target
    still to be executed. The segmented teleop reader has its own same-row
    contract and does not allow a next-row offset across a pause.
    """
    return 0 if has_pauses else 1


def build_validation_dataset(dataset, validation_root, work_dir, samples_per_episode):
    """Build a validation dataset with fixed action windows and training statistics.

    Args:
        dataset: Effective training dataset configuration.
        validation_root: Held-out LeRobot dataset view.
        work_dir: Directory containing the computed training statistics.
        samples_per_episode: Number of evenly spaced windows per episode.

    Returns:
        The validation dataset config and ordered validation frame indices.
    """
    import pyarrow.parquet as pq

    if samples_per_episode < 1:
        raise ValueError("evaluation.samples_per_episode must be positive")
    validation = deepcopy(dataset)
    validation.pop("auto_compute_statistics", None)
    validation["dataset_statistics_path"] = str(work_dir / "dataset_statistics.json")
    source = validation["datasets"][0]
    source["data_root_path"] = [str(validation_root)]
    source["cache_dir"] = str(work_dir / "hf-datasets-validation")
    source["transforms"] = [transform for transform in source["transforms"]
                            if transform["type"] != "OpenPIImageAugment"]
    for transform in source["transforms"]:
        if transform["type"] == "ProcessNiDecLeRobotVideo":
            transform["dataset_root"] = str(validation_root)

    indices = []
    for path in sorted((validation_root / "meta/episodes").rglob("*.parquet")):
        rows = pq.read_table(path, columns=["dataset_from_index", "dataset_to_index"]).to_pylist()
        for row in rows:
            start, end = row["dataset_from_index"], row["dataset_to_index"]
            # Never let the V3 reader replace a terminal observation with a
            # random sample because it has no next command in this episode.
            length = end - start - source["window_start_idx"]
            if length < 1:
                raise ValueError("No executable action in validation episode")
            count = min(samples_per_episode, length)
            indices.extend(start + (2 * i + 1) * length // (2 * count) for i in range(count))
    if not indices:
        raise ValueError(f"No validation windows in {validation_root}")
    return validation, sorted(indices)


def build_recipe(config, dataset_root, checkpoint_dir, work_dir, has_pauses):
    """Build the effective FluxVLA config using its own Tron2 model.

    Args:
        config: Resolved NiDec settings from the training YAML.
        dataset_root: LeRobot v3 dataset or its pause-aware metadata view.
        checkpoint_dir: PyTorch PI0.5 weights and HF tokenizer directory.
        work_dir: Directory for this run and its data cache.
        has_pauses: Whether the dataset uses the upstream segment reader.

    Returns:
        A JSON-serializable FluxVLA training configuration.
    """
    upstream_root = Path(config["fluxvla_root"])
    upstream = runpy.run_path(str(upstream_root / UPSTREAM_RECIPE))
    training = config["training"]
    horizon = config["data"]["action_horizon"]
    mode = training["mode"]
    if mode not in ("lora", "full", "expert"):
        raise ValueError(f"Unsupported training mode: {mode}")
    model = deepcopy(upstream["model"])
    model.update(
        n_action_steps=horizon,
        ori_action_dim=ACTION_DIM,
        loss_action_dim=ACTION_DIM,
        pretrained_name_or_path=str(checkpoint_dir / "model.safetensors"),
        freeze_llm_backbone=mode == "expert",
        freeze_vision_backbone=mode == "expert",
        freeze_projector=mode == "expert",
        freeze_llm_expert=False,
    )
    if mode == "lora":
        lora = runpy.run_path(str(upstream_root / LORA_RECIPE))
        model.update({key: value for key, value in lora["model"].items()
                      if key.startswith("lora_") or key in ("use_lora", "modules_to_save")})
        model.update(lora_rank=training["lora_rank"], lora_alpha=training["lora_alpha"])
    elif "openpi_fp32_flow" in training:
        model["openpi_fp32_flow"] = training["openpi_fp32_flow"]

    loader = deepcopy(upstream["train_dataloader"])
    loader.update(
        per_device_batch_size=training["batch_size"],
        per_device_num_workers=training["workers"],
    )
    dataset = loader["dataset"]
    for key in ("dataset_statistics", "dataset_statistics_path"):
        dataset.pop(key, None)
    # The upstream Tron2 profile computes quantiles after applying the exact
    # 16-channel state-relative-arm / absolute-gripper transform.
    dataset["auto_compute_statistics"] = dict(profile="tron2")
    source = dataset["datasets"][0]
    source.update(
        type="ParquetDatasetV3",
        data_root_path=[str(dataset_root)],
        cache_dir=str(work_dir / "hf-datasets"),
        instruction_source="subtask" if has_pauses else "task",
        use_delta=False,
        action_key="action",
        window_start_idx=action_window_start(has_pauses),
        action_window_size=horizon,
    )
    if has_pauses:
        source["subtask_prefix"] = "dense"
        source["supervise_terminal_padding"] = False
    for transform in source["transforms"]:
        if transform["type"] == "ProcessParquetInputs":
            transform.update(
                type="ProcessNiDecLeRobotVideo",
                dataset_root=str(dataset_root),
                video_keys=list(CAMERAS),
                video_backend=config["data"]["video_backend"],
            )
        if transform["type"] == "ProcessPrompts":
            transform["tokenizer"]["model_path"] = str(checkpoint_dir)

    runner = deepcopy(upstream["runner"])
    runner.update(
        max_steps=training["max_steps"],
        save_iter_interval=training["save_every_steps"],
        max_keep_ckpts=training["max_keep_ckpts"],
        grad_accumulation_steps=training["gradient_accumulation"],
        seed=training["seed"],
        enable_gradient_checkpointing=training["gradient_checkpointing"],
        sharding_strategy="full-shard",
        ema_decay=None,
    )
    if mode == "lora":
        # Reuse the official PEFT target modules and DDP runner; keep adapter
        # optimizer weights in FP32 while the frozen base uses BF16.
        for key in ("sharding_strategy", "fsdp_wrap_policy", "change_key_name"):
            runner.pop(key, None)
        runner.update(type="DDPTrainRunner", max_epochs=None,
                      keep_params_fp32=False, keep_lora_trainable_params_fp32=True)
        runner["optimizer"] = deepcopy(lora["runner"]["optimizer"])
    else:
        for key in ("pre_fsdp_param_dtype", "keep_params_fp32", "reduce_in_full_precision"):
            if key in training:
                runner[key] = training[key]
    runner["optimizer"]["lr"] = training["learning_rate"]
    runner["lr_scheduler"].update(
        warmup_steps=training["warmup_steps"],
        decay_steps=training["max_steps"],
        min_lr=training["min_learning_rate"],
    )
    runner["tokenizer"]["model_path"] = str(checkpoint_dir)
    runner["metric"]["active_trackers"] = ["jsonl"]
    imports = ["training.dataset"]
    swanlab = config.get("logging", {}).get("swanlab", {})
    if swanlab.get("enabled", False):
        options = {key: value for key, value in swanlab.items() if key != "enabled"}
        options["log_dir"] = str(Path(config["output_root"]) / options["log_dir"])
        runner["metric"].update(type="NiDecVLAMetric", swanlab_options=options)
        runner["type"] = "NiDec" + runner["type"]
        imports.append("training.metrics")
    effective = dict(
        custom_imports=dict(imports=imports),
        model=model, train_dataloader=loader, runner=runner,
    )
    evaluation = config.get("evaluation", {})
    validation_root = dataset_root.with_name("validation")
    if evaluation.get("every_steps", 0) > 0 and validation_root.is_dir():
        validation, indices = build_validation_dataset(
            dataset, validation_root, work_dir, evaluation["samples_per_episode"])
        effective["val_dataloader"] = dict(dataset=validation)
        runner["evaluator"] = dict(type="NiDecValidationEvaluator",
                                   eval_every=evaluation["every_steps"],
                                   sample_indices=indices, seed=evaluation["seed"])
        imports.append("training.validation")
    return effective
