from pathlib import Path

from src.common.config import load_config


def test_load_config() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg["project"]["name"] == "LipidGPT"
