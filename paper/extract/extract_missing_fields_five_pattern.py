"""Write source_data/missing_fields_five_pattern_auroc.csv, macro AUROC of each method averaged over the five
missingness patterns, with its 95% interval, for Fig. 3b.

Source. BRAN_OVERNIGHT_2026-10-01/missingness_baselines/results/attempt1/aggregate.json (AG05), key
five_pattern/summary/arms/<arm> with fields auroc and ci95. The five patterns are 25%, 50% and 75% clinical-field removal,
retina removed and all clinical measurements removed, weighted equally, as in the paired-difference table
missing_fields_paired_difference.csv, whose source key is five_pattern/summary/contrasts. Values are copied at full
precision. The script asserts the summary status, the five pattern names, and that the paired differences already in
Source Data come from the same summary block.

Run with python extract/extract_missing_fields_five_pattern.py [--out-dir DIR]
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC_REL = 'BRAN_OVERNIGHT_2026-10-01/missingness_baselines/results/attempt1/aggregate.json'
SRC = ROOT / SRC_REL
OUT_DIR = Path(sys.argv[sys.argv.index('--out-dir') + 1]) if '--out-dir' in sys.argv else HERE.parent / 'source_data'
OUT = OUT_DIR / 'missing_fields_five_pattern_auroc.csv'
ARMS = [('BRAN', 'BRAN'), ('Gradient boosting', 'GBM'), ('MICE', 'MICE_LR'), ('Median imputation', 'MEDIAN_LR'),
        ('Late fusion', 'LATE_FUSION')]
PATTERNS = ['all_clinical_hidden', 'clinical_drop25', 'clinical_drop50', 'clinical_drop75', 'no_retina']

raw = SRC.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
agg = json.loads(raw)
fp = agg['five_pattern']
assert fp['status'] == 'supported' or fp['summary']['status'] == 'supported'
assert sorted(fp['patterns']) == PATTERNS, sorted(fp['patterns'])
summ = fp['summary']
assert summ['status'] == 'supported'
assert sorted(summ['arms']) == sorted(k for _, k in ARMS)

# the paired differences already in Source Data come from the same block
pd_rows = list(csv.DictReader(open(HERE.parent / 'source_data' / 'missing_fields_paired_difference.csv')))
assert pd_rows and all('five_pattern/summary/contrasts' in r['source_key'] for r in pd_rows), 'paired-difference source'
assert all(r['source_sha256'] == sha for r in pd_rows)

rows = []
for label, key in ARMS:
    a = summ['arms'][key]
    lo, hi = a['ci95']
    assert lo <= a['auroc'] <= hi
    rows.append({'method': label, 'arm_key': key, 'macro_auroc_mean_five_patterns': repr(a['auroc']),
                 'ci95_low': repr(lo), 'ci95_high': repr(hi), 'patterns': ';'.join(PATTERNS),
                 'source_file': SRC_REL, 'source_key': f'five_pattern/summary/arms/{key}', 'source_sha256': sha})
OUT_DIR.mkdir(parents=True, exist_ok=True)
with open(OUT, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
print(OUT, hashlib.sha256(OUT.read_bytes()).hexdigest())
for r in rows:
    print(f"  {r['method']:18s} {float(r['macro_auroc_mean_five_patterns']):.4f} ({float(r['ci95_low']):.4f} to {float(r['ci95_high']):.4f})")
