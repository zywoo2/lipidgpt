import pandas as pd

from src.diffusion_generator.chem_validity import evaluate_candidate_frame, load_rdkit


def test_evaluate_candidate_frame_reports_rdkit_availability() -> None:
    candidates = pd.DataFrame({"smiles": ["CCO", "not-a-smiles"]})

    out, metrics = evaluate_candidate_frame(
        candidates,
        training_smiles=["CCO"],
        enabled=True,
        max_training_canonicalization=5,
    )

    assert "rdkit_valid" in out.columns
    assert "canonical_smiles" in out.columns
    assert "canonical_novelty_score" in out.columns
    assert metrics["enabled"] is True
    assert metrics["evaluated"] == 2
    if load_rdkit().available:
        assert metrics["available"] is True
        assert metrics["valid"] >= 1
        assert metrics["validity_rate"] is not None
    else:
        assert metrics["available"] is False
        assert metrics["validity_rate"] is None
        assert metrics["failure_reasons"]["rdkit_unavailable"] == 2


def test_evaluate_candidate_frame_can_be_disabled() -> None:
    candidates = pd.DataFrame({"smiles": ["CCO"]})

    out, metrics = evaluate_candidate_frame(candidates, enabled=False)

    assert out.iloc[0]["rdkit_error"] == "rdkit_disabled"
    assert metrics["enabled"] is False
    assert metrics["reason"] == "rdkit_disabled"
