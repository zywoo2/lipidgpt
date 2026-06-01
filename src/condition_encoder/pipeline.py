from pathlib import Path
import json
import pandas as pd


def run_condition_encoder(cfg: dict) -> None:
    """Module B: Text-to-condition encoding with semi-supervised learning."""
    from src.condition_encoder.semi_supervised import (
        build_adapter_design,
        load_or_create_supervised_data,
        compute_encoder_stats,
    )
    from src.condition_encoder.adapter_trainer import run_adapter_training
    
    semi_cfg = cfg.get("semi_supervised", {})
    b_cfg = cfg.get("module_b_config", {})
    
    if not semi_cfg.get("enabled", False):
        print("Step B: condition encoder skipped (semi_supervised disabled)")
        return
    
    supervised_path = Path(b_cfg.get("supervised_data_path", "data/labeled/text_condition_pairs.jsonl"))
    unsupervised_path = Path(b_cfg.get("unsupervised_data_path", "data/processed/lipids_processed.csv"))
    reports_dir = Path(cfg.get("data", {}).get("processed_dir", "data/processed"))
    
    # Load or initialize supervised dataset
    sup_data, sup_count = load_or_create_supervised_data(
        supervised_path,
        initial_size=b_cfg.get("initial_supervised_samples", 50),
    )
    
    # Load unsupervised SMILES pool (already cleaned by Module A)
    uns_data = pd.read_csv(unsupervised_path) if unsupervised_path.exists() else pd.DataFrame()
    uns_count = len(uns_data) if not uns_data.empty else 0
    
    # Compute statistics for reporting
    adapter_design = build_adapter_design(b_cfg)
    stats = compute_encoder_stats(
        supervised_count=sup_count,
        unsupervised_count=uns_count,
        model_name=b_cfg.get("model_name", "unknown"),
        training_strategy=b_cfg.get("training_strategy", "unknown"),
        adapter_design=adapter_design,
    )
    
    # Save report
    report_path = reports_dir / "condition_encoder_report.json"
    adapter_output_dir = Path(cfg.get("data", {}).get("generated_dir", "data/generated")) / "condition_encoder_adapter"
    adapter_training_enabled = bool(b_cfg.get("adapter_training_enabled", True))

    adapter_summary = None
    if adapter_training_enabled:
        adapter_summary = run_adapter_training(
            output_dir=adapter_output_dir,
            supervised_count=sup_count,
            unsupervised_count=uns_count,
            adapter_design=adapter_design,
            model_name=b_cfg.get("model_name", "unknown"),
            training_strategy=b_cfg.get("training_strategy", "unknown"),
        )
        stats["adapter_training"] = adapter_summary

    report_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    
    print(
        f"Step B: condition encoder initialized "
        f"(supervised={sup_count}, unsupervised={uns_count}, "
        f"strategy={b_cfg.get('training_strategy')}, "
        f"adapter_training={'on' if adapter_training_enabled else 'off'}, "
        f"report={report_path})"
    )
