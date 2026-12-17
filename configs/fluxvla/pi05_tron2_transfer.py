"""Adapt the upstream Tron2 PI0.5 recipe to the NiDec transfer dataset."""

from pathlib import Path


CAMERAS = tuple(f"observation.images.{camera}" for camera in (
    "cam_high", "cam_left_wrist", "cam_right_wrist",
))
ACTION_DIM = 21
UPSTREAM_RECIPE = Path("configs/pi05/pi05_paligemma_tron2_full_finetune.py")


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
    from mmengine import Config

    upstream = Config.fromfile(str(Path(config["fluxvla_root"]) / UPSTREAM_RECIPE))
    training = config["training"]
    horizon = config["data"]["action_horizon"]
    model = upstream.model.to_dict()
    model.update(
        n_action_steps=horizon,
        ori_action_dim=ACTION_DIM,
        loss_action_dim=ACTION_DIM,
        pretrained_name_or_path=str(checkpoint_dir / "model.safetensors"),
        freeze_llm_backbone=training["freeze_backbones"],
        freeze_vision_backbone=training["freeze_backbones"],
    )

    loader = upstream.train_dataloader.to_dict()
    loader.update(
        per_device_batch_size=training["batch_size"],
        per_device_num_workers=training["workers"],
    )
    dataset = loader["dataset"]
    for key in ("dataset_statistics", "dataset_statistics_path"):
        dataset.pop(key, None)
    dataset["auto_compute_statistics"] = dict(
        profile="absolute", state_key="observation.state", action_key="action",
    )
    source = dataset["datasets"][0]
    source.update(
        type="ParquetDatasetV3",
        data_root_path=[str(dataset_root)],
        cache_dir=str(work_dir / "hf-datasets"),
        instruction_source="subtask" if has_pauses else "task",
        use_delta=False,
        action_key="action",
        window_start_idx=0,
        action_window_size=horizon,
    )
    source.pop("supervise_terminal_padding", None)
    if has_pauses:
        source["subtask_prefix"] = "dense"
    source["transforms"] = [transform for transform in source["transforms"]
                            if transform["type"] != "RelativeActions"]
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

    runner = upstream.runner.to_dict()
    runner.update(
        max_steps=training["max_steps"],
        save_iter_interval=training["save_every_steps"],
        grad_accumulation_steps=training["gradient_accumulation"],
        seed=training["seed"],
        enable_gradient_checkpointing=training["gradient_checkpointing"],
        sharding_strategy="full-shard",
        ema_decay=None,
    )
    runner["optimizer"]["lr"] = training["learning_rate"]
    runner["lr_scheduler"].update(
        warmup_steps=training["warmup_steps"],
        decay_steps=training["max_steps"],
        min_lr=training["min_learning_rate"],
    )
    runner["tokenizer"]["model_path"] = str(checkpoint_dir)
    runner["metric"]["active_trackers"] = ["jsonl"]
    return dict(
        custom_imports=dict(imports=["nidec_lerobot_video"]),
        model=model, train_dataloader=loader, runner=runner,
    )
