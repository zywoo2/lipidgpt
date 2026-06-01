from pathlib import Path
import json
import pandas as pd


def run_active_learning(cfg: dict) -> None:
    """Module F: Uncertainty-driven sampling suggestion for active learning."""
    from src.active_learning.uncertainty_sampling import (
        generate_active_learning_suggestions,
    )
    
    semi_cfg = cfg.get("semi_supervised", {})
    f_cfg = cfg.get("module_f_config", {})
    b_cfg = cfg.get("module_b_config", {})
    
    if not semi_cfg.get("enabled", False):
        print("Step F: active learning skipped (semi_supervised disabled)")
        return
    
    unsupervised_path = Path(b_cfg.get("unsupervised_data_path", "data/processed/lipids_processed.csv"))
    reports_dir = Path(cfg.get("data", {}).get("processed_dir", "data/processed"))
    
    # Load unsupervised SMILES pool
    if not unsupervised_path.exists():
        print(f"Step F: unsupervised data not found at {unsupervised_path}")
        return
    
    uns_data = pd.read_csv(unsupervised_path)
    
    # Generate suggestions for next labeling round
    suggestions = generate_active_learning_suggestions(
        data=uns_data,
        sample_size=f_cfg.get("candidate_pool_size", 100),
        uncertainty_threshold=f_cfg.get("uncertainty_threshold", 0.5),
    )
    
    # Save suggestions for manual review
    suggestions_path = reports_dir / "active_learning_candidates.jsonl"
    with suggestions_path.open("w", encoding="utf-8") as f:
        for suggestion in suggestions:
            f.write(json.dumps(suggestion, ensure_ascii=False) + "\n")
    
    print(
        f"Step F: active learning suggestions generated "
        f"(candidates={len(suggestions)}, "
        f"report={suggestions_path})"
    )
