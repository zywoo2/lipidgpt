from pathlib import Path
import argparse

from src.active_learning.pipeline import run_active_learning
from src.common.config import load_config
from src.condition_encoder.pipeline import run_condition_encoder
from src.data_pipeline.pipeline import run_data_pipeline
from src.diffusion_generator.pipeline import run_diffusion_generator
from src.ranking.pipeline import run_ranking
from src.validation.pipeline import run_validation

def run(config: str = "configs/default.yaml") -> None:
    """Run LipidGPT pipeline with a config file."""
    config_path = Path(config)
    cfg = load_config(config_path)

    print(f"LipidGPT pipeline started with {config_path}")

    if cfg["pipeline"].get("run_data_pipeline", True):
        run_data_pipeline(cfg)
    if cfg["pipeline"].get("run_condition_encoder", True):
        run_condition_encoder(cfg)
    if cfg["pipeline"].get("run_diffusion_generator", True):
        run_diffusion_generator(cfg)
    if cfg["pipeline"].get("run_validation", True):
        run_validation(cfg)
    if cfg["pipeline"].get("run_ranking", True):
        run_ranking(cfg)
    if cfg["pipeline"].get("run_active_learning", True):
        run_active_learning(cfg)

    print("LipidGPT pipeline completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LipidGPT pipeline")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    args = parser.parse_args()
    run(config=args.config)
