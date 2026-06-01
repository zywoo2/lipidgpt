from __future__ import annotations

import argparse
from pathlib import Path

from src.data_pipeline.fetchers import DEFAULT_CHEMBL_QUERIES, bootstrap_public_raw_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap public raw data for LipidGPT")
    parser.add_argument("--raw-dir", default="data/raw", help="Target raw data directory")
    parser.add_argument("--chembl-limit", type=int, default=20, help="ChEMBL records per query")
    parser.add_argument("--pubchem-limit", type=int, default=10, help="PubChem candidates per query")
    parser.add_argument("--timeout", type=int, default=120, help="HTTP timeout (seconds)")
    parser.add_argument("--retries", type=int, default=2, help="Retry attempts for HTTP fetch")
    parser.add_argument(
        "--include-pubchem",
        action="store_true",
        help="Also fetch PubChem compounds via autocomplete + property API",
    )
    parser.add_argument(
        "--include-assays",
        action="store_true",
        help="Also fetch ChEMBL assay search results",
    )
    parser.add_argument(
        "--queries",
        nargs="*",
        default=None,
        help="Custom ChEMBL queries; defaults to built-in keyword set",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    queries = args.queries if args.queries else DEFAULT_CHEMBL_QUERIES

    written = bootstrap_public_raw_data(
        raw_dir=raw_dir,
        chembl_queries=queries,
        chembl_limit_per_query=args.chembl_limit,
        include_pubchem=args.include_pubchem,
        pubchem_limit_per_query=args.pubchem_limit,
        include_assays=args.include_assays,
        timeout=args.timeout,
        retries=args.retries,
    )

    if not written:
        print("No files written from public sources.")
        return

    print("Public raw data sync completed:")
    for path in written:
        print(f"- {path}")


if __name__ == "__main__":
    main()
