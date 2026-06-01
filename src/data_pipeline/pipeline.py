from __future__ import annotations

from datetime import datetime
from pathlib import Path
import hashlib
import json
import re

import pandas as pd

from src.data_pipeline.fetchers import DEFAULT_CHEMBL_QUERIES, bootstrap_public_raw_data


KNOWN_LINKERS = ["CONH", "COO", "CO", "SO", "O", "S"]


def _detect_smiles_column(df: pd.DataFrame) -> str | None:
    for candidate in ["smiles", "SMILES", "Smiles", "canonical_smiles"]:
        if candidate in df.columns:
            return candidate
    return None


def _standardize_smiles(smiles: object) -> str:
    # Keep the largest component for salts and strip whitespace noise.
    if smiles is None:
        return ""
    if pd.isna(smiles):
        return ""

    text = str(smiles)
    if not text or text.lower() in {"nan", "none"}:
        return ""

    cleaned = "".join(text.split())
    if "." in cleaned:
        parts = [p for p in cleaned.split(".") if p]
        if parts:
            cleaned = max(parts, key=len)
    return cleaned


def _inchi_key_surrogate(smiles: str) -> str:
    return hashlib.sha1(smiles.encode("utf-8")).hexdigest()


def _safe_numeric_filter(df: pd.DataFrame, col: str, lower: float, upper: float) -> pd.DataFrame:
    if col not in df.columns:
        return df
    numeric = pd.to_numeric(df[col], errors="coerce")
    mask = numeric.between(lower, upper) | numeric.isna()
    out = df.loc[mask].copy()
    out[col] = numeric.loc[mask]
    return out


def _fill_missing_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col not in out.columns:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
        median = out[col].median()
        if pd.notna(median):
            out[col] = out[col].fillna(median)
    return out


def _fragment_smiles(smiles: str) -> tuple[str, str, str]:
    """
    Heuristic fragment split for MVP:
    - head: region around first nitrogen-like center
    - linker: first known linker token if present
    - tail: remaining hydrophobic-like suffix
    """
    n_match = re.search(r"N", smiles)
    linker = ""
    linker_pos = -1
    for token in KNOWN_LINKERS:
        pos = smiles.find(token)
        if pos != -1:
            linker = token
            linker_pos = pos
            break

    if linker_pos != -1:
        head = smiles[:linker_pos] or smiles[: max(1, len(smiles) // 3)]
        tail = smiles[linker_pos + len(linker) :] or smiles[max(1, len(smiles) // 3) :]
        return head, linker, tail

    if n_match:
        split = min(len(smiles), n_match.start() + 1)
        head = smiles[:split]
        tail = smiles[split:]
        if not tail:
            tail = smiles[max(1, len(smiles) // 2) :]
        return head, "", tail

    split = max(1, len(smiles) // 2)
    return smiles[:split], "", smiles[split:]


def _load_raw_tables(raw_dir: Path) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    for path in sorted(raw_dir.glob("*.csv")):
        df = pd.read_csv(path)
        df["source_file"] = path.name
        tables.append(df)
    for path in sorted(raw_dir.glob("*.json")):
        df = pd.read_json(path)
        df["source_file"] = path.name
        tables.append(df)
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)


def _source_breakdown(df: pd.DataFrame) -> dict[str, int]:
    if "source_db" not in df.columns:
        return {}
    counts = df["source_db"].fillna("unknown").value_counts(dropna=False)
    return {str(key): int(value) for key, value in counts.to_dict().items()}


def run_data_pipeline(cfg: dict) -> None:
    """Run Module A: ingestion, cleaning, dedup, and fragment extraction."""
    data_cfg = cfg.get("data", {})
    raw_dir = Path(data_cfg.get("raw_dir", "data/raw"))
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    fragments_dir = Path(data_cfg.get("fragments_dir", "data/fragments"))
    bootstrap_public_sources = data_cfg.get("bootstrap_public_sources", True)
    chembl_queries = data_cfg.get("chembl_queries", DEFAULT_CHEMBL_QUERIES)
    chembl_limit_per_query = int(data_cfg.get("chembl_limit_per_query", 20))
    include_pubchem = bool(data_cfg.get("include_pubchem", False))
    pubchem_limit_per_query = int(data_cfg.get("pubchem_limit_per_query", 20))

    processed_dir.mkdir(parents=True, exist_ok=True)
    fragments_dir.mkdir(parents=True, exist_ok=True)

    raw_df = _load_raw_tables(raw_dir)
    if raw_df.empty:
        if bootstrap_public_sources:
            try:
                written = bootstrap_public_raw_data(
                    raw_dir,
                    chembl_queries=chembl_queries,
                    chembl_limit_per_query=chembl_limit_per_query,
                    include_pubchem=include_pubchem,
                    pubchem_limit_per_query=pubchem_limit_per_query,
                )
                raw_df = _load_raw_tables(raw_dir)
                if written:
                    print(
                        "Step A: bootstrapped raw data from public sources "
                        f"({', '.join(path.name for path in written)})"
                    )
            except Exception as exc:
                print(f"Step A: public source bootstrap failed ({exc})")

        if raw_df.empty:
            template = pd.DataFrame(
                {
                    "smiles": ["CCN(CC)CCOC(=O)CCCCCCCC"],
                    "molecular_weight": [271.44],
                    "logP": [4.2],
                    "pKa": [6.4],
                    "activity": [0.65],
                    "source_db": ["template"],
                }
            )
            template_path = raw_dir / "sample_lipids.csv"
            raw_dir.mkdir(parents=True, exist_ok=True)
            template.to_csv(template_path, index=False)
            print(f"Step A: no raw data found, template generated at {template_path}")
            return

    smiles_col = _detect_smiles_column(raw_df)
    if not smiles_col:
        raise ValueError("Step A failed: no SMILES column found in raw data.")

    work = raw_df.copy()
    work["smiles"] = work[smiles_col].astype(str).map(_standardize_smiles)
    work = work[work["smiles"].str.len() > 0].copy()
    work["inchi_key"] = work["smiles"].map(_inchi_key_surrogate)
    work = work.drop_duplicates(subset=["inchi_key"], keep="first")

    work = _safe_numeric_filter(work, "molecular_weight", 100, 1000)
    work = _safe_numeric_filter(work, "logP", -2, 10)
    work = _safe_numeric_filter(work, "pKa", 2, 12)
    work = _fill_missing_numeric(work, ["molecular_weight", "logP", "pKa", "activity"])

    fragments = work["smiles"].map(_fragment_smiles)
    work[["head_fragment", "linker_fragment", "tail_fragment"]] = pd.DataFrame(
        fragments.tolist(), index=work.index
    )

    processed_path = processed_dir / "lipids_processed.csv"
    heads_path = fragments_dir / "heads.csv"
    linkers_path = fragments_dir / "linkers.csv"
    tails_path = fragments_dir / "tails.csv"
    report_path = processed_dir / "data_report.json"

    work.to_csv(processed_path, index=False)
    work[["head_fragment"]].drop_duplicates().rename(columns={"head_fragment": "fragment"}).to_csv(
        heads_path, index=False
    )
    work[["linker_fragment"]].drop_duplicates().rename(columns={"linker_fragment": "fragment"}).to_csv(
        linkers_path, index=False
    )
    work[["tail_fragment"]].drop_duplicates().rename(columns={"tail_fragment": "fragment"}).to_csv(
        tails_path, index=False
    )

    report = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "raw_rows": int(len(raw_df)),
        "processed_rows": int(len(work)),
        "source_breakdown": _source_breakdown(work),
        "unique_heads": int(work["head_fragment"].nunique()),
        "unique_linkers": int(work["linker_fragment"].nunique()),
        "unique_tails": int(work["tail_fragment"].nunique()),
        "outputs": {
            "processed": str(processed_path),
            "heads": str(heads_path),
            "linkers": str(linkers_path),
            "tails": str(tails_path),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        "Step A: data pipeline completed "
        f"(raw={len(raw_df)}, processed={len(work)}, heads={report['unique_heads']}, "
        f"linkers={report['unique_linkers']}, tails={report['unique_tails']})"
    )
