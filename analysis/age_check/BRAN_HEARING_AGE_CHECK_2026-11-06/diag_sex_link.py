#!/usr/bin/env python3
"""Why the sex link found no rows. Prints match counts, code frequencies floored to 20 and id format classes only."""
import csv, re, sys
from collections import Counter
ROOT = '$BRAN_WORKSPACE'
DATA = '/Volumes/Extreme/AIREADI_raw/aireadi-container/849e8f67-8355-4ded-a48e-019320371848/dataset'
sys.path.insert(0, ROOT)
from run_bran_multisource_retinal_features_v2 import quiet


def shape(s):
    return re.sub(r'[A-Za-z]', 'a', re.sub(r'\d', '9', str(s)))


def floor(n):
    return int(n // 20 * 20)


def cells(counter, top=6):
    """Category counts floored to 20, with every category under 20 pooled and unnamed."""
    keep = [(c, floor(n)) for c, n in counter.most_common(top) if n >= 20]
    rest = sum(n for c, n in counter.items() if (c, floor(n)) not in keep)
    return keep + ([('pooled, each under 20 or beyond the top categories', floor(rest))] if rest >= 20 else [])


with quiet():
    import bran_september_push_io_v1 as source
    ctx = source.load_context()[0]
ids = [str(i) for i in ctx['raw_cohort'].patient_ids]
out = {'cohort_ids_floor20': floor(len(ids)), 'cohort_id_formats': cells(Counter(shape(i) for i in ids), 3)}
for name, path, key, delim in [('person', DATA + '/clinical_data/person.csv', 'person_id', ','), ('participants', DATA + '/participants.tsv', 'person_id', '\t')]:
    with open(path, newline='') as fh:
        rows = list(csv.DictReader(fh, delimiter=delim))
    keys = [str(r.get(key, '')) for r in rows]
    ks = set(keys)
    out[name] = {
        'columns': list(rows[0].keys()) if rows else [],
        'rows_floor20': floor(len(rows)),
        'key_formats': cells(Counter(shape(k) for k in keys), 3),
        'exact_matches_floor20': floor(sum(i in ks for i in ids)),
        'matches_after_int_floor20': floor(sum(i.lstrip('0') in {k.lstrip('0') for k in ks} for i in ids)),
    }
    if name == 'person':
        out[name]['gender_codes'] = cells(Counter(r.get('gender_concept_id', '') for r in rows), 5)
        for col in ('gender_source_value', 'gender_source_concept_id', 'race_concept_id', 'race_source_value'):
            out[name][col] = cells(Counter(r.get(col, '') for r in rows))
print(out)
