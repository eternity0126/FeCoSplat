from hydra.experimental.callback import Callback
from omegaconf import DictConfig, open_dict


class TestOutput(Callback):
    """Keep Hydra's per-run files out of single-run evaluations."""

    def on_run_start(self, config: DictConfig, **kwargs) -> None:
        if config.mode != "test":
            return

        hydra = config.hydra
        hydra.run.dir = "."
        hydra.output_subdir = None

        # FileHandler opens the log even if it isn't attached to the root logger.
        logging = hydra.job_logging
        if "file" in logging.get("handlers", {}):
            with open_dict(logging.handlers):
                del logging.handlers.file
            if "file" in logging.root.handlers:
                logging.root.handlers.remove("file")
