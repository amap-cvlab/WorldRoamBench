from pathlib import Path
from hydra import compose, initialize_config_dir


def parse_untyped_config(config_name="default", hydra_args=None, config_dir=None):
    with initialize_config_dir(config_dir=str(Path(config_dir).resolve()), version_base=None):
        return compose(config_name=config_name, overrides=list(hydra_args or []))
