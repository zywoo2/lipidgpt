from pathlib import Path

import pandas as pd

from src.data_pipeline.paper_label_generator import generate_text_condition_pairs


def test_generate_text_condition_pairs_with_pubchem_bootstrap(tmp_path: Path) -> None:
    pubchem_csv = tmp_path / "pubchem_compounds.csv"
    pd.DataFrame(
        {
            "query": ["ionizable lipid", "transfection"],
            "compound_name": ["Ionizable lipid-1", "DOTAP Transfection Reagent"],
            "smiles": ["", "CC[N+](C)(C)CCO"],
            "inchi_key": ["AAAA", "BBBB"],
        }
    ).to_csv(pubchem_csv, index=False)

    pairs = generate_text_condition_pairs(
        include_standard=False,
        include_paper_insights=False,
        paper_dir=None,
        pubchem_csv_path=pubchem_csv,
        pubchem_pair_limit=2,
        min_pairs=2,
        resolve_structures=False,
        output_path=None,
    )

    assert len(pairs) >= 2
    pubchem_pairs = [p for p in pairs if p["source"] == "pubchem_bootstrap"]
    assert len(pubchem_pairs) == 2
    assert "reference_compound" in pubchem_pairs[0]["condition"]
