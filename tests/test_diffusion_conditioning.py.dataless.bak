from pathlib import Path
import json

from src.diffusion_generator.conditioning import (
    build_generation_condition,
    score_smiles_quality,
    score_text_against_condition,
)
from src.diffusion_generator.digress_scaffold import run_digress_scaffold


def test_build_generation_condition_from_labeled_jsonl(tmp_path: Path) -> None:
    labeled = tmp_path / "pairs.jsonl"
    rows = [
        {
            "text": "liver lipid",
            "condition": {
                "target_tissue": "liver",
                "head_group": ["ionizable_amine"],
                "linker": ["ester"],
                "tail_length": "C16",
                "toxicity_max": 0.1,
            },
        },
        {
            "text": "spleen lipid",
            "condition": {
                "target_tissue": "spleen",
                "head_group": ["ionizable_amine"],
                "linker": ["ether"],
                "tail_length": "C18",
                "toxicity_max": 0.2,
            },
        },
    ]
    labeled.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
        encoding="utf-8",
    )

    profile = build_generation_condition(supervised_path=labeled, strategy="aggregate")

    assert profile.strategy == "aggregate"
    assert profile.sample_count == 2
    assert profile.head_group == ["ionizable_amine"]
    assert set(profile.linker) == {"ester", "ether"}
    assert round(profile.toxicity_max or 0.0, 4) == 0.15
    assert "N" in profile.preferred_motifs


def test_condition_score_and_quality_are_separate_signals() -> None:
    profile = build_generation_condition(
        explicit_condition={
            "head_group": ["ionizable_amine"],
            "linker": ["ester"],
            "tail_length": "C8",
        }
    )

    matched = score_text_against_condition("CCNCCOC(=O)OCCCC", profile)
    unmatched = score_text_against_condition("CCCCCCCCCCCC", profile)

    assert matched > unmatched
    assert score_smiles_quality("CCN(CC)CCOC(=O)CCCC") > 0.8
    assert score_smiles_quality("CCN]]((==") < 0.6


def test_conditioned_scaffold_outputs_scored_candidates() -> None:
    profile = build_generation_condition(
        explicit_condition={
            "head_group": ["ionizable_amine"],
            "linker": ["ether"],
            "tail_length": "C6",
        }
    )
    records = [
        {
            "smiles": "CCNCCO",
            "head_fragment": "CCN",
            "linker_fragment": "CO",
            "tail_fragment": "CCO",
        },
        {
            "smiles": "CCCCCC",
            "head_fragment": "CCC",
            "linker_fragment": "",
            "tail_fragment": "CCC",
        },
    ]

    artifacts = run_digress_scaffold(
        smiles_pool=[record["smiles"] for record in records],
        fragment_records=records,
        condition_profile=profile,
        target_candidates=4,
        max_len=30,
        diffusion_steps=5,
        beta_start=0.02,
        beta_end=0.25,
        seed=7,
        cfg_scale=3.0,
        quality_threshold=0.1,
        max_attempts=80,
    )

    assert artifacts.metrics["conditioned"] is True
    assert artifacts.metrics["mean_condition_score"] > 0
    assert len(artifacts.candidates) > 0
    assert {"condition_score", "quality_score", "candidate_score"} <= set(
        artifacts.candidates[0]
    )
