from pathlib import Path
import json

import pandas as pd

from src.diffusion_generator.pipeline import run_diffusion_generator


def test_run_diffusion_generator_outputs_candidates_and_report(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    fragments_dir = tmp_path / "fragments"
    generated_dir = tmp_path / "generated"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    fragments_dir.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        {
            "smiles": ["CCNCCO", "CCOCCN", "CCNCCOC(=O)C"],
            "head_fragment": ["CCN", "CCO", "CCN"],
            "linker_fragment": ["CO", "CC", "OC"],
            "tail_fragment": ["CCO", "CCN", "C(=O)C"],
        }
    ).to_csv(processed_dir / "lipids_processed.csv", index=False)

    pd.DataFrame({"fragment": ["CCN", "CCO"]}).to_csv(fragments_dir / "heads.csv", index=False)
    pd.DataFrame({"fragment": ["CO", "OC"]}).to_csv(fragments_dir / "linkers.csv", index=False)
    pd.DataFrame({"fragment": ["CCO", "CCC"]}).to_csv(fragments_dir / "tails.csv", index=False)

    cfg = {
        "project": {"seed": 42},
        "data": {
            "raw_dir": str(raw_dir),
            "processed_dir": str(processed_dir),
            "fragments_dir": str(fragments_dir),
            "generated_dir": str(generated_dir),
        },
        "module_c_config": {
            "target_candidates": 8,
            "max_sampling_attempts": 200,
            "mode": "fragment_diffusion_scaffold",
            "condition": {
                "enabled": True,
                "strategy": "explicit",
                "explicit_condition": {
                    "head_group": ["ionizable_amine"],
                    "linker": ["ether"],
                    "tail_length": "C6",
                },
                "cfg_scale": 2.0,
                "quality_threshold": 0.1,
            },
            "rdkit": {
                "enabled": True,
                "max_training_canonicalization": 20,
            },
        },
    }

    run_diffusion_generator(cfg)

    out_path = generated_dir / "diffusion_candidates.csv"
    report_path = processed_dir / "diffusion_report.json"

    assert out_path.exists()
    assert report_path.exists()

    out_df = pd.read_csv(out_path)
    assert len(out_df) > 0
    assert len(out_df) <= 8
    assert "smiles" in out_df.columns
    assert "novelty_score" in out_df.columns
    assert "condition_score" in out_df.columns
    assert "quality_score" in out_df.columns
    assert "candidate_score" in out_df.columns
    assert "rdkit_valid" in out_df.columns
    assert "canonical_smiles" in out_df.columns
    assert "canonical_novelty_score" in out_df.columns

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["module"] == "C_diffusion_generator"
    assert report["output"]["generated_candidates"] == len(out_df)
    assert report["config"]["condition"]["enabled"] is True
    assert "mean_condition_score" in report["output"]
    assert report["config"]["rdkit"]["enabled"] is True
    assert "rdkit_metrics" in report
    assert "rdkit_validity_rate" in report["output"]
