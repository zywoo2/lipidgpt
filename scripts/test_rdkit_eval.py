"""Quick RDKit validation test for P1."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import pandas as pd
from src.diffusion_generator.chem_validity import evaluate_candidate_frame, load_rdkit

# 1. Check RDKit
r = load_rdkit()
print(f"\n{'='*50}")
print(f"P1: RDKit Status")
print(f"{'='*50}")
print(f"  RDKit available: {r.available}")
if r.error:
    print(f"  Error: {r.error}")

# 2. Load existing candidates
cand_path = Path("data/generated/diffusion_candidates.csv").resolve()
print(f"\n{'='*50}")
print(f"P1: Evaluating {cand_path.name}")
print(f"{'='*50}")
candidates = pd.read_csv(str(cand_path))
print(f"  Loaded {len(candidates)} candidates")

# 3. Run RDKit evaluation
out, metrics = evaluate_candidate_frame(
    candidates,
    training_smiles=[],
    enabled=True,
)

# 4. Print results
print(f"\n{'='*50}")
print(f"P1: Results")
print(f"{'='*50}")
print(f"  Evaluated:        {metrics['evaluated']}")
print(f"  Valid:            {metrics['valid']}")
print(f"  Invalid:          {metrics['invalid']}")
print(f"  Validity rate:    {metrics['validity_rate']}")
print(f"  Uniqueness rate:  {metrics['canonical_uniqueness_rate']}")
print(f"  Novelty rate:     {metrics['canonical_novelty_rate']}")
print(f"  Failure reasons:")
for reason, count in metrics.get("failure_reasons", {}).items():
    print(f"    - {reason}: {count}")

# 5. Show examples
valid = out[out["rdkit_valid"] == True]
invalid = out[out["rdkit_valid"] == False]

print(f"\nSample valid candidates:")
for _, row in valid.head(3).iterrows():
    print(f"  {str(row['smiles'])[:45]:45s} MW={row['mol_weight']:7.1f} logP={row['logp']:6.2f}")

print(f"\nSample invalid candidates:")
for _, row in invalid.head(3).iterrows():
    print(f"  {str(row['smiles'])[:35]:35s} -> {row['rdkit_error']}")

# 6. Save
out.to_csv("data/generated/diffusion_candidates_rdkit.csv", index=False)
with open("data/processed/rdkit_validation_report.json", "w") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

print(f"\n{'='*50}")
print(f"P1 Complete! Files saved:")
print(f"  data/generated/diffusion_candidates_rdkit.csv")
print(f"  data/processed/rdkit_validation_report.json")
print(f"{'='*50}")
