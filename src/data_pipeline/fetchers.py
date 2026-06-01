from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any
import json
import time
from urllib.parse import quote
from urllib.request import urlopen

import pandas as pd


LIPIDMAPS_IDS_URL = "https://www.lipidmaps.org/files/?file=lipidmaps_ids_cc0&ext=tsv"
CHEMBL_API_BASE = "https://www.ebi.ac.uk/chembl/api/data"
PUBCHEM_AUTOCOMPLETE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/autocomplete/compound"
PUBCHEM_PROPERTY_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid"
DEFAULT_CHEMBL_QUERIES = [
    "ionizable lipid",
    "lipid nanoparticle",
    "mRNA delivery",
    "transfection",
    "endosomal escape",
]


def _download_text(url: str, timeout: int = 60, retries: int = 2) -> str:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urlopen(url, timeout=timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download URL after retries: {url}") from last_error


def _download_json(url: str, timeout: int = 60, retries: int = 2) -> dict[str, Any]:
    return json.loads(_download_text(url, timeout=timeout, retries=retries))


def fetch_lipidmaps_records(timeout: int = 120, retries: int = 2) -> pd.DataFrame:
    text = _download_text(LIPIDMAPS_IDS_URL, timeout=timeout, retries=retries)
    df = pd.read_csv(StringIO(text), sep="\t")
    rename_map = {
        "lm_id": "source_id",
        "inchi_key": "inchi_key",
        "smiles": "smiles",
        "obsolete_id": "obsolete_id",
    }
    df = df.rename(columns=rename_map)
    keep = [col for col in ["source_id", "inchi_key", "smiles", "obsolete_id"] if col in df.columns]
    out = df[keep].copy()
    out["source_db"] = "lipidmaps"
    return out


def _build_chembl_search_url(resource: str, query: str, limit: int) -> str:
    encoded_query = quote(query)
    return f"{CHEMBL_API_BASE}/{resource}/search.json?q={encoded_query}&limit={limit}"


def fetch_chembl_molecules(
    queries: list[str] | None = None,
    limit_per_query: int = 20,
    timeout: int = 60,
    retries: int = 2,
) -> pd.DataFrame:
    queries = queries or DEFAULT_CHEMBL_QUERIES
    rows: list[dict[str, Any]] = []
    for query in queries:
        payload = _download_json(
            _build_chembl_search_url("molecule", query, limit_per_query),
            timeout=timeout,
            retries=retries,
        )
        for molecule in payload.get("molecules", []):
            structures = molecule.get("molecule_structures") or {}
            properties = molecule.get("molecule_properties") or {}
            rows.append(
                {
                    "source_db": "chembl",
                    "source_id": molecule.get("molecule_chembl_id"),
                    "query": query,
                    "smiles": structures.get("canonical_smiles"),
                    "inchi_key": structures.get("standard_inchi_key"),
                    "molecular_weight": properties.get("full_mwt") or properties.get("mw_freebase"),
                    "logP": properties.get("alogp"),
                    "chembl_pref_name": molecule.get("pref_name"),
                    "max_phase": molecule.get("max_phase"),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates(subset=["source_id", "smiles", "query"])


def fetch_chembl_assays(
    queries: list[str] | None = None,
    limit_per_query: int = 20,
    timeout: int = 60,
    retries: int = 2,
) -> pd.DataFrame:
    queries = queries or DEFAULT_CHEMBL_QUERIES
    rows: list[dict[str, Any]] = []
    for query in queries:
        payload = _download_json(
            _build_chembl_search_url("assay", query, limit_per_query),
            timeout=timeout,
            retries=retries,
        )
        for assay in payload.get("assays", []):
            rows.append(
                {
                    "source_db": "chembl_assay",
                    "source_id": assay.get("assay_chembl_id"),
                    "query": query,
                    "description": assay.get("description"),
                    "assay_type": assay.get("assay_type"),
                    "assay_organism": assay.get("assay_organism"),
                    "bao_label": assay.get("bao_label"),
                    "document_chembl_id": assay.get("document_chembl_id"),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates(subset=["source_id", "query"])


def _pubchem_autocomplete(query: str, limit: int, timeout: int = 60, retries: int = 2) -> list[str]:
    encoded_query = quote(query)
    url = f"{PUBCHEM_AUTOCOMPLETE_URL}/{encoded_query}/JSON?limit={limit}"
    payload = _download_json(url, timeout=timeout, retries=retries)
    return payload.get("dictionary_terms", {}).get("compound", [])


def _fetch_pubchem_by_name(name: str, timeout: int = 60, retries: int = 2) -> dict[str, Any] | None:
    encoded_name = quote(name)
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{encoded_name}/property/CanonicalSMILES,IsomericSMILES,InChIKey,MolecularFormula/JSON"
    )
    payload = _download_json(url, timeout=timeout, retries=retries)
    props = payload.get("PropertyTable", {}).get("Properties", [])
    if not props:
        return None
    return props[0]


def fetch_pubchem_compounds(
    queries: list[str] | None = None,
    limit_per_query: int = 20,
    timeout: int = 60,
    retries: int = 2,
) -> pd.DataFrame:
    queries = queries or DEFAULT_CHEMBL_QUERIES
    rows: list[dict[str, Any]] = []

    for query in queries:
        names = _pubchem_autocomplete(
            query=query,
            limit=limit_per_query,
            timeout=timeout,
            retries=retries,
        )
        for name in names:
            try:
                item = _fetch_pubchem_by_name(name, timeout=timeout, retries=retries)
            except Exception:
                item = None
            if not item:
                continue
            rows.append(
                {
                    "source_db": "pubchem",
                    "source_id": item.get("CID"),
                    "query": query,
                    "compound_name": name,
                    "smiles": item.get("CanonicalSMILES"),
                    "isomeric_smiles": item.get("IsomericSMILES"),
                    "inchi_key": item.get("InChIKey"),
                    "molecular_formula": item.get("MolecularFormula"),
                }
            )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates(subset=["source_id", "smiles", "query"])


def bootstrap_public_raw_data(
    raw_dir: Path,
    chembl_queries: list[str] | None = None,
    chembl_limit_per_query: int = 20,
    include_pubchem: bool = False,
    pubchem_limit_per_query: int = 20,
    include_assays: bool = True,
    timeout: int = 90,
    retries: int = 2,
) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    try:
        lipidmaps = fetch_lipidmaps_records(timeout=timeout, retries=retries)
        if not lipidmaps.empty:
            path = raw_dir / "lipidmaps_lmsd.csv"
            lipidmaps.to_csv(path, index=False)
            written.append(path)
    except Exception as exc:
        print(f"Warning: lipidmaps fetch failed ({exc})")

    try:
        chembl_molecules = fetch_chembl_molecules(
            queries=chembl_queries,
            limit_per_query=chembl_limit_per_query,
            timeout=timeout,
            retries=retries,
        )
        if not chembl_molecules.empty:
            path = raw_dir / "chembl_molecules.csv"
            chembl_molecules.to_csv(path, index=False)
            written.append(path)
    except Exception as exc:
        print(f"Warning: chembl molecule fetch failed ({exc})")

    if include_pubchem:
        try:
            pubchem_compounds = fetch_pubchem_compounds(
                queries=chembl_queries,
                limit_per_query=pubchem_limit_per_query,
                timeout=timeout,
                retries=retries,
            )
            if not pubchem_compounds.empty:
                path = raw_dir / "pubchem_compounds.csv"
                pubchem_compounds.to_csv(path, index=False)
                written.append(path)
        except Exception as exc:
            print(f"Warning: pubchem fetch failed ({exc})")

    if include_assays:
        try:
            chembl_assays = fetch_chembl_assays(
                queries=chembl_queries,
                limit_per_query=chembl_limit_per_query,
                timeout=timeout,
                retries=retries,
            )
            if not chembl_assays.empty:
                path = raw_dir / "chembl_assays.csv"
                chembl_assays.to_csv(path, index=False)
                written.append(path)
        except Exception as exc:
            print(f"Warning: chembl assay fetch failed ({exc})")

    return written
