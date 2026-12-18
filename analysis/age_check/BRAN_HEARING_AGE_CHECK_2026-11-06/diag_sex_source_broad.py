#!/usr/bin/env python3
"""Find where AI-READI records sex. Prints table names, question names and answer counts floored to 20 only.

Counts are table rows, not participants, and the floor of 20 applies to rows. One-off diagnostic, see PROTOCOL_SEX.md.
"""
import csv, os, re
from collections import Counter, defaultdict
DATA = '/Volumes/Extreme/AIREADI_raw/aireadi-container/849e8f67-8355-4ded-a48e-019320371848/dataset/clinical_data'
PAT = re.compile(r'(?i)(sex|gender|birth|male|female|woman|man\b)')
floor = lambda n: int(n // 20 * 20)


def cells(counter, top=6):
    """Category counts floored to 20, with every category under 20 pooled and unnamed."""
    keep = [(c, floor(n)) for c, n in counter.most_common(top) if n >= 20]
    rest = sum(n for c, n in counter.items() if (c, floor(n)) not in keep)
    return keep + ([('pooled, each under 20 or beyond the top categories', floor(rest))] if rest >= 20 else [])
print('tables', sorted(os.listdir(DATA)))
for name in sorted(os.listdir(DATA)):
    if not name.endswith('.csv') or name == 'person.csv':
        continue
    with open(os.path.join(DATA, name), newline='') as fh:
        r = csv.DictReader(fh)
        cols = r.fieldnames or []
        src = [c for c in cols if c.endswith('source_value') and not c.startswith('value')]
        val = [c for c in cols if c.startswith('value_as') or c == 'value_source_value']
        answers = defaultdict(Counter)
        for row in r:
            for c in src:
                q = row.get(c, '')
                if q and PAT.search(q):
                    a = '|'.join(row.get(v, '') for v in val)
                    answers[q][a[:40]] += 1
    for q, cnt in answers.items():
        if sum(cnt.values()) >= 20:  # a question answered by fewer than 20 rows is not shown at all
            print(name, '::', q[:80], '::', cells(cnt))
