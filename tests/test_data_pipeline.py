from pathlib import Path
import json

import pandas as pd

from src.data_pipeline import fetchers
from src.data_pipeline.pipeline import run_data_pipeline


def _cfg(base: Path) -> dict:
    return {
        "data": {
            "raw_dir": str(base / "raw"),
            "processed_dir": str(base / "processed"),
            "fragments_dir": str(base / "fragments"),
            "bootstrap_public_sources": False,
        }
    }


def test_run_data_pipeline_generates_template_when_raw_empty(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    run_data_pipeline(cfg)
    assert (tmp_path / "raw" / "sample_lipids.csv").exists()


def test_run_data_pipeline_processes_csv(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "smiles": ["CCN(CC)CCOC(=O)CCCC", "CCN(CC)CCOC(=O)CCCC"],
            "molecular_weight": [250.0, 250.0],
            "logP": [3.5, 3.5],
            "pKa": [6.5, 6.5],
        }
    ).to_csv(raw_dir / "mock.csv", index=False)

    run_data_pipeline(cfg)

    processed = tmp_path / "processed" / "lipids_processed.csv"
    report = tmp_path / "processed" / "data_report.json"
    heads = tmp_path / "fragments" / "heads.csv"
    linkers = tmp_path / "fragments" / "linkers.csv"
    tails = tmp_path / "fragments" / "tails.csv"

    assert processed.exists()
    assert report.exists()
    assert heads.exists()
    assert linkers.exists()
    assert tails.exists()

    out = pd.read_csv(processed)
    assert len(out) == 1
    assert "head_fragment" in out.columns
    assert "tail_fragment" in out.columns


def test_fetch_lipidmaps_records_parses_tsv(monkeypatch) -> None:
    payload = "lm_id\tinchi_key\tsmiles\tobsolete_id\nLMTEST1\tABC\tCCN(CC)CCOC(=O)CCCC\tOLD1\n"

    monkeypatch.setattr(fetchers, "_download_text", lambda url, timeout=60, retries=2: payload)

    out = fetchers.fetch_lipidmaps_records()
    assert len(out) == 1
    assert out.iloc[0]["source_db"] == "lipidmaps"
    assert out.iloc[0]["source_id"] == "LMTEST1"


def test_fetch_chembl_molecules_parses_json(monkeypatch) -> None:
    payload = {
        "molecules": [
            {
                "molecule_chembl_id": "CHEMBLTEST1",
                "pref_name": "Test Lipid",
                "max_phase": 0,
                "molecule_structures": {
                    "canonical_smiles": "CCN(CC)CCOC(=O)CCCC",
                    "standard_inchi_key": "XYZ",
                },
                "molecule_properties": {
                    "full_mwt": "250.0",
                    "alogp": "3.5",
                },
            }
        ]
    }

    monkeypatch.setattr(fetchers, "_download_json", lambda url, timeout=60, retries=2: payload)

    out = fetchers.fetch_chembl_molecules(queries=["ionizable lipid"], limit_per_query=2)
    assert len(out) == 1
    assert out.iloc[0]["source_db"] == "chembl"
    assert out.iloc[0]["source_id"] == "CHEMBLTEST1"
    assert out.iloc[0]["smiles"] == "CCN(CC)CCOC(=O)CCCC"


def test_run_data_pipeline_bootstraps_public_sources(tmp_path: Path, monkeypatch) -> None:
    cfg = _cfg(tmp_path)
    cfg["data"]["bootstrap_public_sources"] = True
    cfg["data"]["chembl_queries"] = ["ionizable lipid"]
    cfg["data"]["chembl_limit_per_query"] = 2

    def fake_bootstrap(
        raw_dir: Path,
        chembl_queries: list[str] | None = None,
        chembl_limit_per_query: int = 20,
        include_pubchem: bool = False,
        pubchem_limit_per_query: int = 20,
    ):
        raw_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "source_db": ["lipidmaps"],
                "source_id": ["LMTEST1"],
                "smiles": ["CCN(CC)CCOC(=O)CCCC"],
                "inchi_key": ["ABC"],
            }
        ).to_csv(raw_dir / "lipidmaps_lmsd.csv", index=False)
        pd.DataFrame(
            {
                "source_db": ["chembl"],
                "source_id": ["CHEMBLTEST1"],
                "query": ["ionizable lipid"],
                "smiles": ["CCN(CC)CCOC(=O)CCCCCC"],
                "inchi_key": ["XYZ"],
            }
        ).to_csv(raw_dir / "chembl_molecules.csv", index=False)
        return [raw_dir / "lipidmaps_lmsd.csv", raw_dir / "chembl_molecules.csv"]

    monkeypatch.setattr("src.data_pipeline.pipeline.bootstrap_public_raw_data", fake_bootstrap)

    run_data_pipeline(cfg)

    processed = pd.read_csv(tmp_path / "processed" / "lipids_processed.csv")
    report = json.loads((tmp_path / "processed" / "data_report.json").read_text(encoding="utf-8"))

    assert len(processed) == 2
    assert report["source_breakdown"]["lipidmaps"] == 1
    assert report["source_breakdown"]["chembl"] == 1
