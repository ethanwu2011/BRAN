"""Compare regenerated Source Data in a staging folder with the current CSVs.

For every CSV in the staging folder that also exists in source_data, every
column of the current file must exist in the new file with the same number of
rows, and every value must agree. A value agrees when the two strings are
equal or both parse to the same float. Where the current file is known to hold
rounded values (listed in ROUNDED, with the decimals it was rounded to), the new
full-precision value must round half up to the current value at those decimals.
Changed provenance text (source_file, source_key, precision) is listed apart.
Anything else is a real difference and is printed with both values.

With --strict, a file passes only if every column of the current file keeps its
position and every cell outside the provenance columns keeps its exact text, so
that the values are byte for byte the same and new columns are only added at the
end. Reworded provenance cells are listed. This is the test for a change that
adds provenance columns and must leave every value alone.

Run with python extract/compare_staging.py [--strict] [STAGING] [CURRENT]
Exits 1 if any real difference is found.
"""
import csv
import sys
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
STRICT = "--strict" in sys.argv[1:]
ARGS = [a for a in sys.argv[1:] if a != "--strict"]
STAGING = Path(ARGS[0]) if len(ARGS) > 0 else HERE / "source_data_v2"
CURRENT = Path(ARGS[1]) if len(ARGS) > 1 else HERE / "source_data"
# For each file, {column: decimals the current file was rounded to}, with an optional row filter.
ROUNDED = {
    "fig3c_family_auroc.csv": ({"auroc": 3, "ci_low": 3, "ci_high": 3}, None),
    "fig5b_groups.csv": ({"mean_bmi": 4, "mean_cgm_glucose": 4}, None),
    "fig5b_recovery.csv": ({"log_loss": 4, "ci_low": 4, "ci_high": 4}, None),
    "fig5c_liver.csv": ({"pct_difference": 4, "ci_low": 4, "ci_high": 4}, None),
    "fig5d_mortality.csv": ({"pct_higher_hazard": 2, "ci_low": 2, "ci_high": 2}, None),
    "ed2_paired_auroc_difference.csv": ({"ci_low": 3, "ci_high": 3}, lambda r: r["row"] == "7"),
}
PROVENANCE = {"source_file", "source_key", "precision"}


def num(s):
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


real = 0
for new_path in sorted(STAGING.glob("*.csv")):
    old_path = CURRENT / new_path.name
    if not old_path.exists():
        print(f"NEW        {new_path.name} ({len(rows(new_path))} rows), no current file to compare")
        continue
    old, new = rows(old_path), rows(new_path)
    if STRICT:
        with open(old_path, newline="") as f:
            old_cells = list(csv.reader(f))
        with open(new_path, newline="") as f:
            new_cells = list(csv.reader(f))
        width = len(old_cells[0])
        head = old_cells[0]
        same = len(old_cells) == len(new_cells) and new_cells[0][:width] == head
        notes = []
        for i, (o, n) in enumerate(zip(old_cells[1:], new_cells[1:]), 1):
            for j, c in enumerate(head):
                nv = n[j] if j < len(n) else None
                if nv == o[j]:
                    continue
                if c in PROVENANCE:
                    notes.append(f"    row {i} {c}: {o[j]!r} -> {nv!r}")
                else:
                    same = False
                    print(f"    row {i} {c}: current {o[j]!r}  new {nv!r}")
        added = new_cells[0][width:] if new_cells else []
        print(f"{'SAME      ' if same else 'DIFFERENT '} {new_path.name} rows {len(new_cells) - 1}, "
              f"{width} current columns in place, every value cell {'has the same text' if same else 'CHANGED'}, "
              f"{len(notes)} provenance cells reworded, added columns {added}")
        for line in notes:
            print(line)
        real += not same
        continue
    missing = [c for c in old[0] if c not in new[0]] if old else []
    if len(old) != len(new) or missing:
        print(f"DIFFERENT  {new_path.name} rows {len(old)} -> {len(new)}, missing columns {missing}")
        real += 1
        continue
    rounded_cols, row_filter = ROUNDED.get(new_path.name, ({}, None))
    n_equal = n_rounded = 0
    notes, diffs = [], []
    for i, (o, n) in enumerate(zip(old, new), 1):
        for c, ov in o.items():
            nv = n[c]
            if ov == nv:
                n_equal += 1
                continue
            if c in PROVENANCE:
                notes.append(f"    row {i} {c}: {ov!r} -> {nv!r}")
                continue
            a, b = num(ov), num(nv)
            if a is not None and b is not None and float(ov) == float(nv):
                n_equal += 1
                continue
            d = rounded_cols.get(c)
            if d is not None and a is not None and b is not None and (row_filter is None or row_filter(o)):
                q = Decimal(1).scaleb(-d)
                if b.quantize(q, rounding=ROUND_HALF_UP) == a.quantize(q):
                    n_rounded += 1
                    continue
            diffs.append(f"    row {i} {c}: current {ov!r}  new {nv!r}")
    extra = [c for c in new[0] if c not in old[0]]
    tag = "DIFFERENT " if diffs else "SAME      "
    print(f"{tag} {new_path.name} rows {len(new)}, {n_equal} values identical, {n_rounded} current values are the "
          f"new values rounded, added columns {extra}")
    for line in diffs + notes:
        print(line)
    real += bool(diffs)
print("REAL DIFFERENCES IN", real, "FILES")
sys.exit(1 if real else 0)
