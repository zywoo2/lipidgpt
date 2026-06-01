from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json

import pandas as pd
from src.diffusion_generator.chem_validity import evaluate_candidate_frame
from src.diffusion_generator.conditioning import build_generation_condition
from src.diffusion_generator.digress_scaffold import run_digress_scaffold


def run_diffusion_generator(cfg: dict) -> None:
    """Module C: condition-aware candidate generation and validity reporting."""
    data_cfg = cfg.get("data", {})
    c_cfg = cfg.get("module_c_config", {})

    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    generated_dir = Path(data_cfg.get("generated_dir", "data/generated"))

    processed_path = processed_dir / "lipids_processed.csv"
    if not processed_path.exists():
        print(f"Step C: diffusion generator skipped (missing {processed_path})")
        return

    processed_df = pd.read_csv(processed_path)
    if processed_df.empty or "smiles" not in processed_df.columns:
        print("Step C: diffusion generator skipped (no processed smiles)")
        return

    smiles_pool = [
        str(v).strip()
        for v in processed_df["smiles"].dropna().tolist()
        if str(v).strip()
    ]

    target_candidates = int(c_cfg.get("target_candidates", 120))
    max_len = int(c_cfg.get("max_sequence_length", 96))
    diffusion_steps = int(c_cfg.get("diffusion_steps", 20))
    beta_start = float(c_cfg.get("beta_start", 0.02))
    beta_end = float(c_cfg.get("beta_end", 0.25))
    project_seed = int(cfg.get("project", {}).get("seed", 42))

    real_training = bool(c_cfg.get("real_training", False))
    num_epochs = int(c_cfg.get("num_epochs", 10))
    batch_size = int(c_cfg.get("batch_size", 32))
    learning_rate = float(c_cfg.get("learning_rate", 1e-3))
    device = str(c_cfg.get("device", "auto"))

    condition_cfg = c_cfg.get("condition", {})
    b_cfg = cfg.get("module_b_config", {})
    condition_enabled = bool(condition_cfg.get("enabled", True))
    supervised_path = Path(
        condition_cfg.get(
            "supervised_data_path",
            b_cfg.get("supervised_data_path", "data/labeled/text_condition_pairs.jsonl"),
        )
    )
    condition_profile = None
    if condition_enabled:
        condition_profile = build_generation_condition(
            explicit_condition=condition_cfg.get("explicit_condition"),
            supervised_path=supervised_path,
            strategy=str(condition_cfg.get("strategy", "aggregate")),
            max_samples=int(condition_cfg.get("max_samples", 120)),
        )
    cfg_scale = float(condition_cfg.get("cfg_scale", 1.5))
    quality_threshold = float(condition_cfg.get("quality_threshold", 0.35))

    rdkit_cfg = c_cfg.get("rdkit", {})
    rdkit_enabled = bool(rdkit_cfg.get("enabled", True))
    max_training_canonicalization = rdkit_cfg.get("max_training_canonicalization", 50000)
    if max_training_canonicalization is not None:
        max_training_canonicalization = int(max_training_canonicalization)

    max_attempts = c_cfg.get("max_sampling_attempts")
    max_attempts = int(max_attempts) if max_attempts is not None else None
    fragment_columns = [
        col
        for col in ["smiles", "head_fragment", "linker_fragment", "tail_fragment"]
        if col in processed_df.columns
    ]
    fragment_records = processed_df[fragment_columns].fillna("").to_dict("records")

    print(
        "Step C: Running diffusion generator "
        f"(real_training={real_training}, "
        f"conditioned={'on' if condition_profile and condition_profile.strategy != 'none' else 'off'}, "
        f"rdkit={'on' if rdkit_enabled else 'off'})"
    )

    artifacts = run_digress_scaffold(
        smiles_pool=smiles_pool,
        target_candidates=target_candidates,
        max_len=max_len,
        diffusion_steps=diffusion_steps,
        beta_start=beta_start,
        beta_end=beta_end,
        seed=project_seed,
        real_training=real_training,
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
        checkpoint_dir=str(generated_dir / "diffusion_checkpoints"),
        fragment_records=fragment_records,
        condition_profile=condition_profile,
        cfg_scale=cfg_scale,
        quality_threshold=quality_threshold,
        max_attempts=max_attempts,
    )

    generated_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    out_path = generated_dir / "diffusion_candidates.csv"
    report_path = processed_dir / "diffusion_report.json"

    out_df = pd.DataFrame(artifacts.candidates)
    out_df, rdkit_metrics = evaluate_candidate_frame(
        out_df,
        training_smiles=smiles_pool,
        enabled=rdkit_enabled,
        max_training_canonicalization=max_training_canonicalization,
    )
    out_df.to_csv(out_path, index=False)

    novelty_mean = float(out_df["novelty_score"].mean()) if not out_df.empty else 0.0
    condition_mean = float(out_df["condition_score"].mean()) if "condition_score" in out_df else 0.0
    quality_mean = float(out_df["quality_score"].mean()) if "quality_score" in out_df else 0.0
    candidate_mean = float(out_df["candidate_score"].mean()) if "candidate_score" in out_df else 0.0
    canonical_novelty = (
        out_df["canonical_novelty_score"].dropna()
        if "canonical_novelty_score" in out_df
        else pd.Series(dtype=float)
    )
    canonical_novelty_mean = (
        float(canonical_novelty.mean()) if not canonical_novelty.empty else None
    )

    report = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "module": "C_diffusion_generator",
        "input": {
            "processed_smiles": int(len(smiles_pool)),
        },
        "config": {
            "target_candidates": target_candidates,
            "max_sequence_length": max_len,
            "diffusion_steps": diffusion_steps,
            "beta_start": beta_start,
            "beta_end": beta_end,
            "seed": project_seed,
            "mode": c_cfg.get("mode", "digress_discrete_scaffold"),
            "real_training": real_training,
            "num_epochs": num_epochs if real_training else None,
            "batch_size": batch_size if real_training else None,
            "device": device if real_training else None,
            "condition": {
                "enabled": condition_enabled,
                "strategy": condition_cfg.get("strategy", "aggregate"),
                "cfg_scale": cfg_scale,
                "quality_threshold": quality_threshold,
                "supervised_data_path": str(supervised_path),
            },
            "rdkit": {
                "enabled": rdkit_enabled,
                "max_training_canonicalization": max_training_canonicalization,
            },
        },
        "output": {
            "generated_candidates": int(len(out_df)),
            "unique_candidates": int(out_df["smiles"].nunique()) if not out_df.empty else 0,
            "mean_novelty_score": round(novelty_mean, 4),
            "mean_condition_score": round(condition_mean, 4),
            "mean_quality_score": round(quality_mean, 4),
            "mean_candidate_score": round(candidate_mean, 4),
            "rdkit_validity_rate": rdkit_metrics.get("validity_rate"),
            "canonical_uniqueness_rate": rdkit_metrics.get("canonical_uniqueness_rate"),
            "canonical_novelty_rate": rdkit_metrics.get("canonical_novelty_rate"),
            "mean_canonical_novelty_score": round(canonical_novelty_mean, 4)
            if canonical_novelty_mean is not None else None,
            "candidates_file": str(out_path),
        },
        "rdkit_metrics": rdkit_metrics,
        "digress_metrics": artifacts.metrics,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        "Step C: diffusion generator completed "
        f"(generated={len(out_df)}, novelty={novelty_mean:.3f}, "
        f"rdkit_validity={rdkit_metrics.get('validity_rate')}, "
        f"real_training={real_training}, "
        f"output={out_path}, report={report_path})"
    )
