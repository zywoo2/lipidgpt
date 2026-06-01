#!/usr/bin/env python3

"""
Generate labeled (text, condition) pairs from standard lipid library and research papers.
Usage: python scripts/generate_paper_labels.py [--output data/labeled/text_condition_pairs.jsonl]
"""

import argparse
import json
from pathlib import Path

from src.data_pipeline.paper_label_generator import (
    generate_text_condition_pairs,
    augment_with_pubchem_queries,
    generate_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate labeled annotation pairs from papers and standard lipids"
    )
    parser.add_argument(
        "--output",
        default="data/labeled/text_condition_pairs.jsonl",
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--report",
        default="data/processed/paper_label_report.json",
        help="Output report path",
    )
    parser.add_argument(
        "--paper-dir",
        default="doc/paper",
        help="Directory containing PDF papers for extraction",
    )
    parser.add_argument(
        "--pubchem-csv",
        default="data/raw/pubchem_compounds.csv",
        help="Optional crawled PubChem CSV to bootstrap extra labeled pairs",
    )
    parser.add_argument(
        "--pubchem-pair-limit",
        type=int,
        default=30,
        help="Maximum pair count to derive from PubChem CSV",
    )
    parser.add_argument(
        "--min-pairs",
        type=int,
        default=120,
        help="Minimum number of labeled pairs to generate (default raised to 120 to expand supervision)",
    )
    parser.add_argument(
        "--include-standard",
        action="store_true",
        default=True,
        help="Include standard lipids (MC3, SM-102, etc.)",
    )
    parser.add_argument(
        "--include-insights",
        action="store_true",
        default=True,
        help="Include insights from research papers",
    )
    parser.add_argument(
        "--augment-pubchem",
        action="store_true",
        help="Add PubChem/ChEMBL lookup suggestions",
    )
    parser.add_argument(
        "--no-resolve-structures",
        action="store_true",
        help="Disable network structure resolution from PubChem",
    )
    
    args = parser.parse_args()
    
    # Generate pairs
    pairs = generate_text_condition_pairs(
        include_standard=args.include_standard,
        include_paper_insights=args.include_insights,
        paper_dir=Path(args.paper_dir),
        pubchem_csv_path=Path(args.pubchem_csv),
        pubchem_pair_limit=args.pubchem_pair_limit,
        min_pairs=args.min_pairs,
        resolve_structures=not args.no_resolve_structures,
        output_path=None,
    )
    
    # Augment with verification queries
    if args.augment_pubchem:
        pairs = augment_with_pubchem_queries(pairs)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(f"Saved {len(pairs)} annotation pairs to {output_path}")
    
    # Generate and save report
    report = generate_report(pairs)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    
    print(f"\n✅ Generated {report['total_pairs']} annotation pairs")
    print(f"   Sources: {report['sources']}")
    print(f"   Head groups: {report['covered_head_groups']}")
    print(f"   Linkers: {report['covered_linkers']}")
    print(f"   Tissues: {report.get('covered_tissues', [])}")
    print(f"   Tail lengths: {report.get('covered_tail_lengths', [])}")
    print(f"   Diversity: {report.get('diversity', {})}")
    print(f"\n📄 Output files:")
    print(f"   - {output_path}")
    print(f"   - {args.report}")


if __name__ == "__main__":
    main()
