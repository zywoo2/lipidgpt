"""RDKit-based validity evaluation for generated candidates."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class RdkitBundle:
    available: bool
    error: str | None = None
    Chem: Any | None = None
    Descriptors: Any | None = None
    Crippen: Any | None = None


def load_rdkit() -> RdkitBundle:
    """Load RDKit lazily so Module C still runs in environments without it."""

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Crippen, Descriptors

        RDLogger.DisableLog("rdApp.*")
        return RdkitBundle(
            available=True,
            Chem=Chem,
            Descriptors=Descriptors,
            Crippen=Crippen,
        )
    except Exception as exc:  # noqa: BLE001
        return RdkitBundle(available=False, error=str(exc))


def _empty_result(smiles: str, reason: str) -> dict[str, Any]:
    return {
        "smiles": smiles,
        "rdkit_valid": False,
        "canonical_smiles": "",
        "rdkit_error": reason,
        "mol_weight": None,
        "logp": None,
        "heavy_atom_count": None,
    }


def evaluate_smiles(smiles: str, rdkit: RdkitBundle | None = None) -> dict[str, Any]:
    """Evaluate a single SMILES string with RDKit sanitize + descriptors."""

    text = str(smiles or "").strip()
    if not text:
        return _empty_result(text, "empty_smiles")

    rdkit = rdkit or load_rdkit()
    if not rdkit.available:
        return {
            **_empty_result(text, "rdkit_unavailable"),
            "rdkit_valid": None,
            "rdkit_error": rdkit.error or "rdkit_unavailable",
        }

    try:
        mol = rdkit.Chem.MolFromSmiles(text, sanitize=True)
        if mol is None:
            return _empty_result(text, "mol_from_smiles_failed")

        canonical = rdkit.Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
        )
        return {
            "smiles": text,
            "rdkit_valid": True,
            "canonical_smiles": canonical,
            "rdkit_error": "",
            "mol_weight": round(float(rdkit.Descriptors.MolWt(mol)), 4),
            "logp": round(float(rdkit.Crippen.MolLogP(mol)), 4),
            "heavy_atom_count": int(mol.GetNumHeavyAtoms()),
        }
    except Exception as exc:  # noqa: BLE001
        return _empty_result(text, exc.__class__.__name__)


def _canonical_training_set(
    smiles_pool: list[str],
    rdkit: RdkitBundle,
    max_training_canonicalization: int | None,
) -> set[str]:
    if not rdkit.available:
        return set()

    known: set[str] = set()
    pool = smiles_pool
    if max_training_canonicalization is not None:
        pool = smiles_pool[:max_training_canonicalization]

    for smiles in pool:
        result = evaluate_smiles(smiles, rdkit)
        canonical = result.get("canonical_smiles")
        if result.get("rdkit_valid") and canonical:
            known.add(str(canonical))
    return known


def evaluate_candidate_frame(
    candidates: pd.DataFrame,
    *,
    training_smiles: list[str] | None = None,
    enabled: bool = True,
    max_training_canonicalization: int | None = 50000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add RDKit validity columns and return aggregate metrics."""

    out = candidates.copy()
    if out.empty:
        return out, {
            "enabled": enabled,
            "available": False,
            "evaluated": 0,
            "valid": 0,
            "invalid": 0,
            "validity_rate": 0.0,
        }

    if not enabled:
        out["rdkit_valid"] = None
        out["canonical_smiles"] = ""
        out["rdkit_error"] = "rdkit_disabled"
        out["mol_weight"] = None
        out["logp"] = None
        out["heavy_atom_count"] = None
        out["canonical_novelty_score"] = None
        return out, {
            "enabled": False,
            "available": False,
            "evaluated": int(len(out)),
            "valid": None,
            "invalid": None,
            "validity_rate": None,
            "reason": "rdkit_disabled",
        }

    rdkit = load_rdkit()
    smiles_values = [str(v) for v in out.get("smiles", pd.Series(dtype=str)).tolist()]
    rows = [evaluate_smiles(smiles, rdkit) for smiles in smiles_values]
    eval_df = pd.DataFrame(rows)

    for col in [
        "rdkit_valid",
        "canonical_smiles",
        "rdkit_error",
        "mol_weight",
        "logp",
        "heavy_atom_count",
    ]:
        out[col] = eval_df[col] if col in eval_df else None

    valid_mask = out["rdkit_valid"] == True  # noqa: E712
    valid_count = int(valid_mask.sum())
    evaluated = int(len(out))
    invalid_count = evaluated - valid_count

    known_canonical = _canonical_training_set(
        training_smiles or [],
        rdkit,
        max_training_canonicalization,
    )
    canonical_novelty: list[float | None] = []
    for _, row in out.iterrows():
        canonical = str(row.get("canonical_smiles") or "")
        if row.get("rdkit_valid") is True and canonical:
            canonical_novelty.append(0.0 if canonical in known_canonical else 1.0)
        else:
            canonical_novelty.append(None)
    out["canonical_novelty_score"] = canonical_novelty

    valid_canonical = [
        str(v)
        for v in out.loc[valid_mask, "canonical_smiles"].dropna().tolist()
        if str(v)
    ]
    unique_valid = len(set(valid_canonical))
    novel_values = [v for v in canonical_novelty if v is not None]
    error_counts = Counter(
        str(v)
        for v in out.loc[~valid_mask, "rdkit_error"].fillna("unknown").tolist()
        if str(v)
    )

    metrics = {
        "enabled": True,
        "available": rdkit.available,
        "error": rdkit.error,
        "evaluated": evaluated,
        "valid": valid_count if rdkit.available else None,
        "invalid": invalid_count if rdkit.available else None,
        "validity_rate": round(valid_count / evaluated, 4) if rdkit.available and evaluated else None,
        "canonical_unique": unique_valid if rdkit.available else None,
        "canonical_uniqueness_rate": round(unique_valid / max(1, valid_count), 4)
        if rdkit.available else None,
        "canonical_novel": int(sum(novel_values)) if rdkit.available else None,
        "canonical_novelty_rate": round(sum(novel_values) / len(novel_values), 4)
        if rdkit.available and novel_values else None,
        "max_training_canonicalization": max_training_canonicalization,
        "failure_reasons": dict(error_counts.most_common(8)),
    }
    if not rdkit.available:
        metrics["failure_reasons"] = {"rdkit_unavailable": evaluated}

    return out, metrics
