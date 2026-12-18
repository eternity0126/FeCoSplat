import os
from dataclasses import asdict, is_dataclass
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from .LocalLogger import LocalLogger


def get_logger_settings(logger):
    """Read the backend selected by logger.backend."""
    if is_dataclass(logger) and not isinstance(logger, type):
        logger = asdict(logger)
    if not isinstance(logger, (dict, DictConfig)):
        raise ValueError("logger must be a mapping with backend and logger settings")
    backend = logger.get("backend", "wandb")
    if backend not in ("wandb", "swanlab"):
        raise ValueError(f"Unknown logger.backend: {backend!r}; use wandb or swanlab")

    if "wandb" in logger or "swanlab" in logger:
        raise ValueError("Place logger settings alongside logger.backend, without nested backend blocks")
    return backend, logger


def create_logger(cfg: DictConfig, output_dir: Path):
    """Select the logger using the flat logger configuration."""
    backend, settings = get_logger_settings(cfg.get("logger"))
    mode = settings.get("mode", "online")
    if cfg.mode != "train" or mode == "disabled":
        return LocalLogger(output_dir / "local")

    name = os.path.basename(output_dir.name)
    config = OmegaConf.to_container(cfg, resolve=True)
    run_id = settings.get("id")
    tags = settings.get("tags")
    tags = list(tags) if tags is not None else None

    if backend == "wandb":
        from pytorch_lightning.loggers.wandb import WandbLogger

        kwargs = {"id": run_id, "resume": "must"} if run_id is not None else {}
        logger = WandbLogger(
            project=settings.get("project"),
            mode=mode,
            name=name,
            tags=tags,
            log_model=False,
            save_dir=output_dir,
            config=config,
            **kwargs,
        )
        # Initialize through Lightning's rank-zero guarded experiment property.
        logger.experiment.log_code("src")
        return logger

    try:
        from swanlab.integration.pytorch_lightning import SwanLabLogger
    except ImportError as exc:
        raise ImportError(
            "SwanLab logging requires swanlab: install it with `pip install -U swanlab`."
        ) from exc

    # SwanLab calls the cloud mode 'cloud', whereas W&B calls it 'online'.
    kwargs = {"id": run_id, "resume": "must"} if run_id is not None else {}
    return SwanLabLogger(
        project=settings.get("project"),
        experiment_name=name,
        mode="cloud" if mode in ("cloud", "online") else mode,
        tags=tags,
        save_dir=str(output_dir),
        log_dir=str(output_dir / "swanlog"),
        config=config,
        **kwargs,
    )
