#!/bin/bash
# P1: RDKit validity evaluation on existing 120 candidates
# Usage: bash scripts/run_p1_rdkit.sh

cd "$(dirname "$0")/.."
PYTHONPATH="$(pwd)" python -c "
import sys, json
sys.path.insert(0, '.')
import pandas as pd
from src.diffusion_generator.chem_validity import load_rdkit, evaluate_smiles

r = load_rdkit()
print(f'RDKit: {r.available}')
if r.error:
    print(f'Error: {r.error}')

df = pd.read_csv('data/generated/diffusion_candidates.csv')
print(f'Candidates: {len(df)}')

valid = 0; invalid = 0; reasons = {}
rows = []
for _, row in df.iterrows():
    s = str(row['smiles'])
    res = evaluate_smiles(s, r)
    rows.append(res)
    if res['rdkit_valid']:
        valid += 1
    else:
        invalid += 1
        e = res.get('rdkit_error', '?')
        reasons[e] = reasons.get(e, 0) + 1

rate = valid / len(df)
print(f'')
print(f'=== P1 Results ===')
print(f'Total:    {len(df)}')
print(f'Valid:    {valid}')
print(f'Invalid:  {invalid}')
print(f'Validity: {rate:.1%}')
print(f'Failures: {reasons}')

# Show sample
print(f'')
print(f'Sample valid canonical SMILES:')
for res in [r for r in rows if r['rdkit_valid']][:5]:
    print(f'  {res[\"canonical_smiles\"][:40]:40s} MW={res[\"mol_weight\"]:7.1f} logP={res[\"logp\"]:6.2f}')

# Save
pd.DataFrame(rows).to_csv('data/generated/diffusion_candidates_rdkit.csv', index=False)
report = {
    'total': len(df),
    'valid': valid,
    'invalid': invalid,
    'validity_rate': round(rate, 4),
    'failure_reasons': reasons
}
json.dump(report, open('data/processed/rdkit_validation_report.json', 'w'), indent=2, ensure_ascii=False)
print(f'')
print(f'Done! Files saved:')
print(f'  data/generated/diffusion_candidates_rdkit.csv')
print(f'  data/processed/rdkit_validation_report.json')
"
