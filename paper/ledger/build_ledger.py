"""Number ledger for the BRAN manuscript. V3.2 is the default, and later versions are chosen with --manuscript and --out.

Writes text_numbers.csv next to this script (or the file named by --out), one row per number printed in the
manuscript text (Abstract, Introduction, Results, Discussion, figure and
Extended Data legends, Methods and back matter). Reviewer comments embedded in
the Markdown are removed first, because they are not printed text. Reference
list entries, superscript citation numbers, figure and panel numbers, dates and
URLs are skipped. Letter-prefixed identifiers and names that contain digits
(type 2 diabetes, DINOv3, ViT-S/16, HbA1c, L2, award numbers) are skipped as
names. The word "one" is skipped because it is used as an article. Other
spelled-out numbers (two to twenty, thirty-three, half) are ledgered.

Every number is matched to a rule in RULES (section 7 below). A rule names where the
number comes from and how to read it. The script reads that value from the
Source Data CSV, the aggregate key or the code file, formats it at the
precision printed in the text (three decimals by default, rounded half up)
and compares. A number with no rule is written as unsourced.

Checks beyond the per-number match. Numbers drawn from the same source value
with different printed values are reported as disagreements. ARITH lists
printed differences whose printed components appear in the text and reports
any that do not subtract exactly. Values whose source is stored one decimal
beyond the printed precision and ends in 5 are flagged as double rounding
risks. Rows whose source is "manuscript text" are self-consistency counts of
items named in the text, not independent sources.

Run with python build_ledger.py for V3.2. Other versions are built as follows.
  V3.3  python build_ledger.py --manuscript <manuscript folder>/BRAN_Manuscript_V3.3_2026-12-13.md --out text_numbers_V3.3.csv
  V3.4  same as V3.3 with BRAN_Manuscript_V3.4_2026-12-13.md and --out text_numbers_V3.4.csv
  V3.5  same as V3.3 with BRAN_Manuscript_V3.5_2026-12-13.md and --out text_numbers_V3.5.csv. Its exploratory-series rules read
        Source Data supp_exploratory_series.csv, so --series is not needed. V3.5 states once in Methods that differences were
        computed before rounding, and the arithmetic check then labels every printed difference with that sentence.
  V3.6  same as V3.3 with BRAN_Manuscript_V3.6_2026-12-13.md and --out text_numbers_V3.6.csv
  V3.11 same as V3.3 with BRAN_Manuscript_V3.11_2026-12-14.md and --out text_numbers_V3.11.csv (shortened legends, rules 7f)

A rule anchor may be one string or a tuple of strings, any of which identifies the sentence, so the same
rules serve V3.2 and V3.3. Rules for numbers that only V3.3 prints never match in V3.2 and are listed as
unused there. Rows whose source type is author_provided are facts that no local record holds, marked as such.

Code release. Every read of the code release goes through git at the pinned commit
REL_COMMIT (git show, git ls-tree and git cat-file), never through the working tree or a branch name, so a later
commit or checkout cannot change a ledger. From V3.6 a claim without a printed number can also be ledgered. A
WORD_CLAIMS rule names a quantifier word ("every") in an anchored sentence and a source that returns how many of
how many items satisfy the claim. Its row prints the word, gives the counts and matches only when all items do.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent                                  # BRAN_FIGURES_FINAL_2026-12-12
ROOT = FIG.parent                                  # project root of the author's workspace
_AP = argparse.ArgumentParser()
_AP.add_argument("--manuscript", default=str(ROOT / "BRAN_SUBMISSION_NATMED_2026-11-05" / "merge_2026-12-12" / "BRAN_Manuscript_V3.2_2026-12-13.md"))
_AP.add_argument("--out", default=str(Path(__file__).resolve().parent / "text_numbers.csv"))
_AP.add_argument("--series", default=str(ROOT / "BRAN_SUBMISSION_NATMED_2026-11-05" / "merge_2026-12-12" / "build" / "exploratory_nhanes_series_v34.csv"),
                 help="table of the exploratory NHANES series written by build/apply_v34.py (V3.4 only)")
_ARGS = _AP.parse_args()
MS = Path(_ARGS.manuscript).resolve()
SD = FIG / "source_data"
IF = FIG / "aggregates"
REL = Path.home() / "code" / "BRAN_paper_release"
# The code commit of the release. Every release read below is a git read of this commit, never of the working tree.
REL_COMMIT = "03a0b57c0a65f7dbc23817f966a927dc49b38a50"
OUT = Path(_ARGS.out) if Path(_ARGS.out).is_absolute() else HERE / _ARGS.out
# From V3.5 the Methods state once that differences were computed before rounding. The arithmetic check then labels every
# printed difference that differs from the difference of its printed components with that sentence.
ROUNDING_SENTENCE = "Differences were computed before rounding."
ROUNDING_IN_METHODS = ROUNDING_SENTENCE in MS.read_text(encoding="utf-8").split("\n## Methods\n", 1)[-1].split("\n## References\n", 1)[0]

# 1. Read and clean the manuscript

BACK_MATTER_SUBSECTIONS = {"Ethics and consent", "Data availability", "Code availability",
                           "Use of large language models"}
BACK_MATTER_SECTIONS = {"Acknowledgments", "Author contributions", "Competing interests"}

COMMENT_START = re.compile(r"\[(?:[^\[\]]|\[[^\[\]]*\])*?\]\{\.comment-start[^}]*\}")
COMMENT_END = re.compile(r"\[\]\{\.comment-end[^}]*\}")
MARK = re.compile(r"\[([^\[\]]*)\]\{\.mark\}")
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)(\{[^}]*\})?")
CITE = re.compile(r"\^[0-9][0-9,\-–]*\^")
URL = re.compile(r"https?://\S+")


def clean(text: str) -> str:
    text = COMMENT_START.sub("", text)
    text = COMMENT_END.sub("", text)
    text = MARK.sub(r"\1", text)
    text = IMAGE.sub("", text)
    text = text.replace("**", "")
    text = text.replace("\\'", "'").replace("\\|", "|")
    text = CITE.sub("", text)
    text = text.replace("--", "–")
    return re.sub(r"\s+", " ", text).strip()


def read_manuscript():
    """Return a list of (section, cleaned paragraph) in reading order."""
    out = []
    h2 = h3 = None
    for raw in MS.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            h2, h3 = line[3:].strip(), None
            continue
        if line.startswith("### "):
            h3 = line[4:].strip()
            continue
        if not line.strip() or h2 is None or h2 == "References":
            continue
        if line.lstrip().startswith("!["):
            continue
        para = clean(line)
        if not para:
            continue
        m = re.match(r"(Extended Data Fig\.|Fig\.) (\d+) \|", para)
        if m:
            section = f"{m.group(1)} {m.group(2)} legend"
        elif h2 == "Methods" and h3 in BACK_MATTER_SUBSECTIONS:
            section = f"Back matter / {h3}"
        elif h2 in BACK_MATTER_SECTIONS:
            section = f"Back matter / {h2}"
        elif h3:
            section = f"{h2} / {h3}"
        else:
            section = h2
        out.append((section, para))
    return out


# 2. Sentences

ABBREV_END = re.compile(r"(?:\bFigs?|\be\.g|\bi\.e|\bet al|\bvs|\bNo|\b[A-Z])\.$")


def split_sentences(para: str):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(]|[a-h], )", para)
    sents = []
    for p in parts:
        if sents and ABBREV_END.search(sents[-1]):
            sents[-1] = sents[-1] + " " + p
        else:
            sents.append(p)
    return [s.strip() for s in sents if s.strip()]


# 3. Numbers

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
SKIP_SPANS = [
    # figure, table and panel references
    re.compile(r"(?:Extended Data |Supplementary )?(?:Figs?\.|Figures?|Tables?)\s+\d+[a-z]?"
               r"(?:(?:\s*,\s*|\s+and\s+|\s+to\s+)(?:\d+[a-z]?|[a-h]\b))*"),
    # dates
    re.compile(rf"\b\d{{1,2}} (?:{MONTHS}) \d{{4}}\b"),
    re.compile(rf"\b(?:{MONTHS}) \d{{4}}\b"),
    URL,
    # names that contain digits
    re.compile(r"\b[Tt]ype 2\b"),
    re.compile(r"\b[Tt]wo-hour\b"),        # name of an outcome (two-hour glucose), only in V3.4
    re.compile(r"\bFont Awesome\b"),
]
IDENTIFIERS = [
    # (pattern, label) whole-token identifiers that are ledgered as one token
    (re.compile(r"\bH-\d{4}-\d{3}-\d{4}\b"), "approval number"),
    (re.compile(r"\b\d{8}\.\d\.\d{4}\.\d{4}\b"), "approval number"),
    (re.compile(r"\b\d+\.\d+\.\d+\b"), "version"),
    (re.compile(r"(?<=version )\d+\.\d+\b"), "version"),
    (re.compile(r"(?<=CC BY )\d+\.\d+\b"), "license version"),
    (re.compile(r"\bfold-?\s?\d\b"), "fold index"),
    (re.compile(r"(?<=folds )\d(?= to \d)"), "fold index"),
    (re.compile(r"(?<=folds \d to )\d\b"), "fold index"),
]
NUM = re.compile(r"(?<![\w./\-])(?P<sign>[−+]|-(?=\d))?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?(?P<pct>%)?(?![\w³²])")
WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
         "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
         "thirty-three": 33, "half": 0.5}
WORD = re.compile(r"\b(thirty-three|" + "|".join(k for k in WORDS if k != "thirty-three") + r")\b", re.I)


def _overlaps(a, spans):
    return any(a[0] < b[1] and b[0] < a[1] for b in spans)


def extract_numbers(sent: str):
    skip = [m.span() for rx in SKIP_SPANS for m in rx.finditer(sent)]
    toks = []
    taken = list(skip)
    for rx, label in IDENTIFIERS:
        for m in rx.finditer(sent):
            if _overlaps(m.span(), taken):
                continue
            toks.append(dict(printed=m.group(0), start=m.start(), end=m.end(), kind_hint=label, word=False))
            taken.append(m.span())
    for m in NUM.finditer(sent):
        if _overlaps(m.span(), taken):
            continue
        text = m.group(0)
        if "," not in m.group("int") and not m.group("frac") and not m.group("pct") and \
                len(m.group("int")) == 4 and 1900 <= int(m.group("int")) <= 2099:
            continue  # a year
        toks.append(dict(printed=text, start=m.start(), end=m.end(), kind_hint="numeral", word=False))
    for m in WORD.finditer(sent):
        if _overlaps(m.span(), taken):
            continue
        toks.append(dict(printed=m.group(0), start=m.start(), end=m.end(), kind_hint="word", word=True))
    toks.sort(key=lambda t: t["start"])
    return toks


def numeric_value(printed: str):
    """Numeric value of a printed token, or None for identifiers."""
    p = printed.strip()
    low = p.lower()
    m = re.fullmatch(r"fold[- ]?(\d)", low)
    if m:
        return Decimal(m.group(1))
    if low in WORDS:
        return Decimal(str(WORDS[low]))
    m = re.fullmatch(r"([−+\-]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(%?)", p)
    if not m:
        return None
    v = Decimal(m.group(2).replace(",", "") + (m.group(3) or ""))
    return -v if m.group(1) in ("−", "-") else v


def decimals_of(printed: str):
    m = re.search(r"\.(\d+)%?$", printed)
    return len(m.group(1)) if m else 0


# 4. Sources. Each constructor returns a Source whose get() reads one value.

def D(x):
    if isinstance(x, bool):
        raise TypeError("boolean is not a number")
    if isinstance(x, Decimal):
        return x
    if isinstance(x, int):
        return Decimal(x)
    if isinstance(x, float):
        return Decimal(repr(x))
    return Decimal(str(x).strip().replace(",", ""))


_cache = {}


def _git(*args) -> bytes:
    return subprocess.run(["git", "-C", str(REL), *args], check=True, capture_output=True).stdout


def _rel_tree():
    """Path to blob id of every file of the release at REL_COMMIT (git ls-tree)."""
    if "rel_tree" not in _cache:
        full = _git("rev-parse", "--verify", REL_COMMIT + "^{commit}").decode().strip()
        if full != REL_COMMIT:
            raise ValueError(f"release commit resolves to {full}, not {REL_COMMIT}")
        tree = {}
        for ent in _git("ls-tree", "-r", "-z", REL_COMMIT).split(b"\0"):
            if not ent:
                continue
            meta, path = ent.split(b"\t", 1)
            _mode, typ, oid = meta.split()
            if typ == b"blob":
                tree[path.decode("utf-8")] = oid.decode()
        _cache["rel_tree"] = tree
    return _cache["rel_tree"]


def _rel_blob_sha256():
    """Path to SHA-256 of the bytes of every file of the release at REL_COMMIT (git cat-file --batch)."""
    if "rel_sha" not in _cache:
        tree = _rel_tree()
        items = sorted(tree.items())
        out = subprocess.run(["git", "-C", str(REL), "cat-file", "--batch"], input="".join(o + "\n" for _, o in items).encode(),
                             check=True, capture_output=True).stdout
        pos, sha = 0, {}
        for path, oid in items:
            nl = out.index(b"\n", pos)
            head = out[pos:nl].split()
            if head[0].decode() != oid or head[1] != b"blob":
                raise ValueError(f"git cat-file returned {head} for {path}")
            size = int(head[2])
            sha[path] = hashlib.sha256(out[nl + 1:nl + 1 + size]).hexdigest()
            pos = nl + 1 + size + 1
        _cache["rel_sha"] = sha
    return _cache["rel_sha"]


def _read(p: Path) -> str:
    """Text of a file. A file of the code release is read with git show at REL_COMMIT, never from the working tree."""
    try:
        rel = p.relative_to(REL)
    except ValueError:
        return p.read_text(encoding="utf-8")
    key = ("rel_text", str(rel))
    if key not in _cache:
        if str(rel) not in _rel_tree():
            raise FileNotFoundError(f"{rel} is not in the release at {REL_COMMIT[:7]}")
        _cache[key] = _git("show", f"{REL_COMMIT}:{rel}").decode("utf-8")
    return _cache[key]


def _json(path: Path):
    if path not in _cache:
        _cache[path] = json.loads(path.read_text(encoding="utf-8"))
    return _cache[path]


def _rows(path: Path, delim=","):
    key = (path, delim)
    if key not in _cache:
        with path.open(encoding="utf-8", newline="") as f:
            _cache[key] = list(csv.DictReader(f, delimiter=delim))
    return _cache[key]


def _walk(d, key: str):
    for part in [p for p in key.split("/") if p != ""]:
        d = d[int(part)] if isinstance(d, list) else d[part]
    return d


def _rel(path: Path) -> str:
    for base, label in ((REL, "code release: "), (ROOT, "")):
        try:
            return label + str(path.relative_to(base))
        except ValueError:
            pass
    return str(path)


NEG = ("negated", lambda v: -v)
X100 = ("times 100", lambda v: v * 100)
HRPCT = ("100 x (HR - 1)", lambda v: (v - 1) * 100)


class Source:
    def __init__(self, stype, path="", key="", get=None, tf=None, note="", verify=None):
        self.stype, self.path, self.key, self.get = stype, path, key, get
        self.tf, self.note, self.verify = tf, note, verify

    def ident(self):
        return (self.path, self.key, self.tf[0] if self.tf else "")


def csv_(file, col, where=None, agg=None, tf=None, note="", verify=None):
    path = SD / file

    def get():
        rows = [r for r in _rows(path) if all(r[k] == v for k, v in (where or {}).items())]
        if callable(agg):
            return agg(rows)
        vals = [D(r[col]) for r in rows]
        if agg is None:
            if len(vals) != 1:
                raise ValueError(f"{file} {where} matched {len(vals)} rows")
            return vals[0]
        return {"min": min, "max": max}[agg](vals)
    w = ", ".join(f"{k}={v}" for k, v in (where or {}).items())
    key = f"{col}" + (f" where {w}" if w else "") + (f", {agg if isinstance(agg, str) else 'derived'} over rows" if agg else "")
    return Source("source_csv", _rel(path), key, get, tf, note, verify)


def js(path, key, tf=None, note="", stype="aggregate", fn=None, base=None):
    p = (base or ROOT) / path

    def get():
        v = _walk(_json(p), key)
        return fn(v) if fn else v
    return Source(stype, _rel(p), key, get, tf, note)


def ifjs(file, key, tf=None, note="", fn=None):
    return js(file, key, tf, note, fn=fn, base=IF)


def table_row(file, panel, match, col, tf=None, note=""):
    """Rows of the locked intermediate files (columns plus rows layout)."""
    p = IF / file

    def get():
        pan = _json(p)["panels"][panel]
        cols = pan["columns"]
        hits = [dict(zip(cols, r)) for r in pan["rows"]]
        hits = [h for h in hits if all(h[k] == v for k, v in match.items())]
        if len(hits) != 1:
            raise ValueError(f"{file} panel {panel} {match} matched {len(hits)} rows")
        return hits[0][col]
    m = ", ".join(f"{k}={v}" for k, v in match.items())
    return Source("aggregate", _rel(p), f"panels.{panel}.rows where {m}, column {col}", get, tf, note)


def tsv(path, match, col, tf=None, note=""):
    p = ROOT / path

    def get():
        hits = [r for r in _rows(p, "\t") if all(r[k] == v for k, v in match.items())]
        if len(hits) != 1:
            raise ValueError(f"{path} {match} matched {len(hits)} rows")
        return hits[0][col]
    m = ", ".join(f"{k}={v}" for k, v in match.items())
    return Source("aggregate", _rel(p), f"{col} where {m}", get, tf, note)


def textrx(path, regex, conv=D, stype="aggregate", base=None, note="", group=1):
    """Regular expression on the text of a file (protocol strings, notes, code)."""
    p = (base or ROOT) / path

    def get():
        m = re.search(regex, _read(p), re.S)
        if not m:
            raise ValueError(f"pattern not found in {path}")
        return conv(m.group(group))
    return Source(stype, _rel(p), f"text matching /{regex}/", get, None, note)


def code(path, regex, conv=D, note="", group=1):
    return textrx(path, regex, conv, "code_constant", REL, note, group)


def codefn(path, keydesc, fn, note=""):
    p = REL / path
    return Source("code_constant", _rel(p), keydesc, lambda: fn(_read(p)), None, note)


def comp(stype, path, keydesc, fn, note=""):
    return Source(stype, path, keydesc, fn, None, note)


def enum(items, note=""):
    return Source("design_fact", "manuscript text", "count of items named: " + "; ".join(items),
                  lambda: Decimal(len(items)), None, note)


def design(note, value=None, path="manuscript text", key="stated design choice"):
    return Source("design_fact", path, key, (lambda: D(value)) if value is not None else None, None, note)


AUTHOR_TYPE = "external_reference" if MS.name == "BRAN_Manuscript_V3.2_2026-12-13.md" else "author_provided"


def ext(note, path="", key=""):
    """A fact that no local record holds. From V3.3 on it is labeled author_provided."""
    return Source(AUTHOR_TYPE, path, key, None, None, note)


def uns(note):
    return Source("unsourced", "", "", None, None, note)


def same(src, note):
    """Reuse a source with an extra note."""
    return Source(src.stype, src.path, src.key, src.get, src.tf, note, src.verify)


# 5. File names

A3 = "modality_contribution_a3_aggregate.json"         # IF copy, same bytes as AG02
CORE = "core_claims.json"                                # IF7
IF4 = "cbc_fig4_source_data.json"
IF6 = "missing_and_external_fig5_source_data.json"
AG03 = "BRAN_OVERNIGHT_2026-10-01/native_vs_fm/runs/execute_attempt3/aggregate.json"
AG03P = "BRAN_OVERNIGHT_2026-10-01/native_vs_fm/runs/execute_attempt3/protocol.json"
AG04 = {"ear": "BRAN_HEARING_AGE_CHECK_2026-11-06/RESULT.json",
        "oa": "BRAN_HEARING_AGE_CHECK_2026-11-06/RESULT_mhoccur_oa.json",
        "dm2": "BRAN_HEARING_AGE_CHECK_2026-11-06/RESULT_mhterm_dm2.json"}
AG05 = "BRAN_OVERNIGHT_2026-10-01/missingness_baselines/results/attempt1/aggregate.json"
AG06 = "BRAN_OVERNIGHT_2026-10-01/eye_blood_completion/EXECUTE_ATTEMPT1/aggregate.json"
AG07 = "BRAN_R7_COMPLETION_UTILITY_U2_REPORT_2026-09-28/aggregate.json"
AG08 = "BRAN_NATMED_PUSH_2026-10-02/fig4_low_hb_clinical_use/EXECUTE_ATTEMPT1/aggregate.json"
AG09 = "BRAN_R7_QUANTILE_Q4_REPORT_2026-09-28/aggregate.json"
AG10 = "BRAN_NATMED_PHASE2_2026-10-05/official_test_r7/score/runs/execute_attempt1/aggregate.json"
AG12 = "BRAN_FIGURE_REVISION_2026-10-21_V2/network/run_attempt4/aggregate.json"
AG13 = "BRAN_FIGURE6_PAIRED_2026-10-24/RUN_ATTEMPT1/aggregate.json"
AG14 = "BRAN_R7_OBESITY_MODALITY_REPORT_V2_2026-10-22/group_means.tsv"
AG15 = "BRAN_R7_OBESITY_RECOVERY_REPORT_V3_2026-10-22/eye_increments.tsv"
AG16 = "BRAN_R7_OBESITY_DIAGNOSTIC_REPORT_V1_2026-10-22/stability.tsv"
AG17 = "BRAN_LIVER_STIFFNESS_D121_REPORT_V3/effects.tsv"
AG18 = "BRAN_LIVER_MARKER_D123_REPORT_V1/effects.tsv"
AG18B = "BRAN_LIVER_MARKER_D123_REPORT_V1/base_references.tsv"
AG19 = "BRAN_NATMED_PHASE2_2026-10-05/death_replication_9904/EXECUTE_ATTEMPT1/aggregate.json"
AG19P = "BRAN_NATMED_PHASE2_2026-10-05/death_replication_9904/EXECUTE_ATTEMPT1/protocol.json"
AG20 = "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/EXECUTE_ATTEMPT2/aggregate.json"
AG21 = "BRAN_OVERNIGHT_2026-10-01/knhanes_2024_external/execute_attempt2/aggregate.json"
AG21P = "BRAN_OVERNIGHT_2026-10-01/knhanes_2024_external/execute_attempt2/protocol.json"
AG22 = "BRAN_R7_INSPIRE_E1_REPORT_2026-09-23/figure_data.json"
AG23 = "BRAN_HIRID_R7_H5_REPORT_V2_2026-09-25/aggregate_table.json"
AG25 = "BRAN_HIRID_R7_Q4_H7_ATTEMPT1/aggregate.json"
AG04S = "BRAN_HEARING_AGE_CHECK_2026-11-06/RESULT_SITE.json"
MSA = "BRAN_MATCHED_SCREENING_V1/aggregate.json"
FMP = "BRAN_NAMED_FM_CACHE_PROTOCOL_V1.json"

F2T, F2G, F2C, F2B = ("fig2_text_macro_auroc_by_input.csv", "fig2_b_macro_gain_table.csv",
                      "fig2_c_condition_difference.csv", "fig2_b_condition_auroc.csv")
MFA, MFD = "missing_fields_auroc.csv", "missing_fields_paired_difference.csv"
MFP = "missing_fields_paired_by_pattern.csv"            # Fig. 3 per-pattern contrasts
F3A, F3C, F4C = "fig3a_macro_auroc.csv", "fig3c_family_auroc.csv", "fig4c_family_fm.csv"
ED1, ED1R, ED2 = "ed1_single_vs_combined.csv", "ed1_bran_reference.csv", "ed2_paired_auroc_difference.csv"
CBM, CBR, CRI = "cbc_b_mae.csv", "cbc_b_retina_age_paired_difference.csv", "cbc_b_reference_intervals.csv"
F5C, F5D = "fig5c_pearson_r.csv", "fig5d_hb_calibration.csv"
EXB, EXC, EXD = ("external_b_knhanes_macro_auroc.csv", "external_c_inspire_mortality_auroc.csv",
                 "external_d_hirid_hemoglobin_mae.csv")


# 6. Reusable sources

S_N1928 = js(MSA, "paired_people", note="AI-READI development adults, exact count named by the "
             "Source Data of Ext. Data Fig. 4a (IF6 panel a)")
S_26 = ifjs(A3, "parameters/endpoint_count", note="A3 aggregate copy, byte-identical to AG02")
S_26NATIVE = ifjs(CORE, "model_identity/native_condition_outputs")
S_9 = ifjs(CORE, "model_identity/native_cbc_outputs")
S_FOLDS = ifjs(A3, "parameters/folds")
S_BOOT_A3 = ifjs(A3, "parameters/bootstrap_draws")
S_BOOT_AG03 = js(AG03, "results/bootstrap/draws")
S_BOOT_AG06 = js(AG06, "bootstrap/draws")
S_BOOT_AG13 = js(AG13, "declarations/bootstrap_draws")
S_BOOT_K = js(AG21P, "parameters/bootstrap/draws", stype="aggregate",
              note="KNHANES run protocol. INSPIRE (AG22 policy bootstrap_draws) and HiRID (IF6 panel g notes) "
                   "also used 1,000 draws")
S_BOOT_AG05 = textrx("BRAN_FIGURES_FINAL_2026-12-12/aggregates/" + IF6, r"Absolute participant-bootstrap 95% intervals, "
                     r"(1,000) paired draws within outer folds", note="IF6 panel b notes, missing-field run AG05")
S_95 = design("nominal two-sided 95% level; every aggregate used here stores ci95 percentile bounds")
S_ROUTES = ifjs(A3, "parameters/routes", fn=lambda v: len(v), note="number of input routes")
S_FMS = enum(["RETFound-Green", "VisionFM", "DINOv3", "Labrador"])
S_IMG_FMS = enum(["RETFound-Green", "DINOv3", "VisionFM"])
S_EXT3 = enum(["KNHANES", "INSPIRE", "HiRID"])
S_SRC6 = enum(["BRSET", "MIMIC-III", "MIMIC-IV", "eICU", "NWICU", "NHANES"])
S_PAT5 = js(AG05, "primary_patterns", fn=len, note="five removal patterns of the missing-field run")
S_ARMS5 = js(AG05, "arms", fn=len, note="BRAN and four comparators")
S_COMP4 = js(AG05, "arms", fn=lambda v: len(v) - 1, note="arms minus BRAN")
S_RATE = {r: code("analysis/missingness_baselines/BRAN_OVERNIGHT_2026-10-01/missingness_baselines/mb_kernel.py",
                  r"EXPECTED_RATES = \(([0-9.]+), ([0-9.]+), ([0-9.]+)\)", group=g,
                  conv=lambda s: D(s) * 100)
          for g, r in ((1, "25%"), (2, "50%"), (3, "75%"))}
S_STATE = ifjs(CORE, "model_identity/state_width")
S_BLOCK = ifjs(CORE, "model_identity/state_blocks", fn=lambda v: v[0] if len(set(v)) == 1 else None)
S_NBLOCK = ifjs(CORE, "model_identity/state_blocks", fn=len)
S_RET384 = ifjs(CORE, "model_identity/retinal_feature_width")
S_43 = ifjs(CORE, "model_identity/eligible_continuous_fields")
S_AGE7 = ifjs(CORE, "model_identity/typed_age_width")
KERNEL = "research/bran_knhanes_input_kernel_v1.py"


def _canonical(text):
    import ast
    names = ast.literal_eval(re.search(r"CANONICAL_NAMES = (\(.*?\n\))", text, re.S).group(1))
    disabled = {int(x) for x in re.search(r"DISABLED_CANONICAL_INDICES = frozenset\(\(([^)]*)\)\)", text).group(1).split(",")}
    width = int(re.search(r"for index in range\((\d+)\) if index not in DISABLED_CANONICAL_INDICES", text).group(1))
    return names, disabled, width


def _n_eligible(text):
    names, disabled, width = _canonical(text)
    return Decimal(len([i for i in range(width) if i not in disabled]))


def _n_blood(text):
    names, disabled, width = _canonical(text)
    stop = int(re.search(r"LABRADOR_BLOOD_FEATURE_STOP = (\d+)",
                         _read(REL / "research/bran_named_fm_extraction_v1.py")).group(1))
    return Decimal(len([i for i in range(min(width, stop)) if i not in disabled]))


def _n_labrador(text):
    import ast
    names, disabled, width = _canonical(_read(REL / KERNEL))
    stop = int(re.search(r"LABRADOR_BLOOD_FEATURE_STOP = (\d+)",
                         _read(REL / "research/bran_named_fm_extraction_v1.py")).group(1))
    amap = ast.literal_eval(re.search(r"LABRADOR_ANALYTE_MAP[^=]*= (\(.*?\n\))", text, re.S).group(1))
    eligible_blood = {names[i] for i in range(min(width, stop)) if i not in disabled}
    return Decimal(len({a[0] for a in amap} & eligible_blood))


S_43CODE = codefn(KERNEL, "CANONICAL_NAMES positions below range(48) minus DISABLED_CANONICAL_INDICES",
                  _n_eligible, note="core_claims model_identity eligible_continuous_fields also gives 43")
S_33 = codefn(KERNEL, "eligible positions below LABRADOR_BLOOD_FEATURE_STOP (38, research/bran_named_fm_extraction_v1.py)",
              _n_blood, note="blood-test fields among the 43 eligible clinical inputs")
S_31 = codefn("research/patient_atlas_foundation_adapters.py",
              "LABRADOR_ANALYTE_MAP names that are eligible blood fields (CANONICAL_NAMES below 38, not disabled)",
              _n_labrador, note="34 analytes in the map, 3 are disabled inputs (calcium and the two urine fields)")
S_KBANDS = js(AG06, "hb_calibration_by_true_band/cbc_cohort_with_retina", fn=len)
S_HB12 = js(AG08, "cutoff_definitions/below_12/g_dl", note="research cutoff of the referral and coverage analyses")
S_AG12_25 = js(AG12, "routes/both/profile_status", fn=lambda v: sum(1 for s in v if s == "supported"))
S_300 = js(AG13, "family/point_evaluable_pairs")
LIVER_SRC = "analysis/liver_stiffness/bran_liver_stiffness_source_d121.py"
LIVER_EFF = "analysis/liver_stiffness/bran_liver_stiffness_effect_d121.py"
S_9875 = code(LIVER_EFF, r"INTERVAL_PERCENT = ([0-9.]+)")
S_FAM4 = code(LIVER_EFF, r"FAMILY_SIZE = (\d+)")
S_LAB19 = js(AG19, "result/part_r_projection/field_loadings_weighted", fn=len,
             note="the 19 raw laboratory fields of the mortality analysis, keys albumin to wbc")
S_K10620 = js(AG21, "results/populations/train_2022_2023/adults_19_to_79")
S_K5600 = js(AG21, "results/populations/test_2024/adults_19_to_79")
S_K7 = js(AG21, "results/populations/endpoints_analysed_2024", fn=len)
S_KMARGIN = js(AG21, "results/screening/primary/margin")
S_K17 = js(AG21P, "parameters/inputs/mapped_sources", fn=len,
           note="KNHANES run protocol, 17 mapped source columns. The Methods list also names 17 fields")
S_INS = lambda label, col="estimate": csv_(EXC, col, {"label": label})
S_KN = lambda label, col="estimate": csv_(EXB, col, {"label": label})
S_HIRID7 = code("research/bran_hirid_v5_observation_kernel.py", r"INPUT_CANDIDATES = MappingProxyType\(\{(.*?)\}\)",
                conv=lambda s: Decimal(len(re.findall(r"\d+: \(", s))))


def _pair_ci(cond_a, cond_b, which):
    def get():
        for p in _json(ROOT / AG13)["pairs"]:
            if set(p["conditions"]) == {cond_a, cond_b}:
                return {"clin": p["cosines"]["clinical"], "both": p["cosines"]["both"],
                        "lo": p["simultaneous95_ci"][0], "hi": p["simultaneous95_ci"][1], "delta": p["delta"]}[which]
        raise ValueError("pair not found")
    return Source("aggregate", AG13, f"pairs where conditions={{{cond_a},{cond_b}}}, "
                  + {"clin": "cosines/clinical", "both": "cosines/both", "lo": "simultaneous95_ci/0",
                     "hi": "simultaneous95_ci/1", "delta": "delta"}[which], get)


POST_HOC_PAIRS = [("mhoccur_hbp", "mhoccur_glc"), ("mhterm_predm", "mhoccur_glc"), ("mhoccur_crt", "mhoccur_fall"),
                  ("mhoccur_ear", "mh_a1c"), ("mhoccur_ear", "mhoccur_clsh"), ("mhoccur_mi", "mhoccur_strk"),
                  ("mhoccur_mi", "mhoccur_cns"), ("mhoccur_strk", "mhoccur_cogn")]


def _posthoc_including_zero():
    n = 0
    for a, b in POST_HOC_PAIRS:
        for p in _json(ROOT / AG13)["pairs"]:
            if set(p["conditions"]) == {a, b}:
                lo, hi = p["simultaneous95_ci"]
                n += int(lo <= 0 <= hi)
    return Decimal(n)


def _communities(net):
    return Decimal(len({r["community"] for r in _rows(SD / "fig5a_nodes.csv") if r["network"] == net}))


def _ridge_lower_r():
    rows = _rows(SD / F5C)
    n = 0
    for v in ("mcv", "mch", "mchc", "rdw", "wbc", "plt"):
        r = {x["arm_key"]: D(x["pearson_r"]) for x in rows if x["value_key"] == v}
        n += int(r["ridge_noncbc_pca64_age"] < r["bran_i_cbc_hidden_with_retina"])
    return Decimal(n)


def _bands(pred):
    rows = [r for r in _rows(SD / F5D) if r["arm_key"] == "bran_i_cbc_hidden_with_retina"]
    return Decimal(sum(1 for r in rows if pred(D(r["mean_bias_g_dl"]))))


def _ridge_lower_mae_lowest_bands():
    rows = _rows(SD / F5D)
    order = sorted({(int(r["band_order"]), r["band_key"]) for r in rows})
    n = 0
    for _, band in order:
        m = {r["arm_key"]: D(r["mae_g_dl"]) for r in rows if r["band_key"] == band}
        if m["ridge_noncbc_pca64_age"] < m["bran_i_cbc_hidden_with_retina"]:
            n += 1
        else:
            break
    return Decimal(n)


def _abstain_all_fewer_than_20():
    cov = _json(ROOT / AG05)["coverage"]
    pats = _json(ROOT / AG05)["primary_patterns"] + ["available"]
    return Decimal(20) if all(cov[p]["abstained_floor20"] == "fewer_than_20" for p in pats) else Decimal(-1)


S_FOLD0_NET = js(AG12, "declarations/frame", fn=lambda s: 0 if s.endswith("fold0") else None,
                 note="network frame retained_R7_fold0. KNHANES protocol frame R7_attempt1_fold0, INSPIRE model "
                      "R7_attempt1_fold0 and HiRID H5 protocol binding/R7/fold 0 agree")
S_FOLD4_LIVER = js("BRAN_LIVER_STIFFNESS_D121_ATTEMPT1/protocol.json", "r7_fold4/fold",
                   note="liver run protocol. The obesity route code loads fold4_R.pt (analysis/obesity_groups/bran_r7_obesity_routes_v1.py)")
S_FOLD4_OBES = code("analysis/obesity_groups/bran_r7_obesity_routes_v1.py", r'private / "fold(\d)_R\.pt"')
AG03FAM = "results/families/eye_alone_bran_retinal_minus_fm_age/macro/paired_differences"
PAIRED = "foundation_comparisons/paired_combined_minus_arm"
MACRO = "foundation_comparisons/macro_arms"
MLP_ARMS = ["mlp_dinov3_generic_clinical_age", "mlp_labrador_clinical_retinal_age",
            "mlp_retfound_green_clinical_age", "mlp_visionfm_last4_clinical_age"]
PCA_ARMS = ["retfound_green_pca64_clinical_age", "dinov3_generic_pca64_clinical_age", "visionfm_last4_pca64_clinical_age"]


def _core(path, fn):
    return lambda: fn(_walk(_json(IF / CORE), path))


S_FM_RET = {
    "rg": (js(AG03, f"{AG03FAM}/retfound_green_age/delta", NEG), js(AG03, f"{AG03FAM}/retfound_green_age/ci95/1", NEG),
           js(AG03, f"{AG03FAM}/retfound_green_age/ci95/0", NEG)),
    "dn": (js(AG03, f"{AG03FAM}/dinov3_generic_age/delta", NEG), js(AG03, f"{AG03FAM}/dinov3_generic_age/ci95/1", NEG),
           js(AG03, f"{AG03FAM}/dinov3_generic_age/ci95/0", NEG)),
    "vf": (csv_(ED2, "estimate", {"row": "7"}, tf=NEG, note="Ext. Data Fig. 2 Source Data row 7, sign reversed"),
           csv_(ED2, "ci_high", {"row": "7"}, tf=NEG, note="sign reversed. The 13 December regeneration reads this interval from AG03",
                verify=js(AG03, f"{AG03FAM}/visionfm_last4_age/ci95/1", NEG)),
           csv_(ED2, "ci_low", {"row": "7"}, tf=NEG, note="sign reversed. The 13 December regeneration reads this interval from AG03",
                verify=js(AG03, f"{AG03FAM}/visionfm_last4_age/ci95/0", NEG))),
}
S_VF_COMB = (ifjs(CORE, f"{PAIRED}/visionfm_last4_clinical_age/delta"),
             ifjs(CORE, f"{PAIRED}/visionfm_last4_clinical_age/ci95/0"),
             ifjs(CORE, f"{PAIRED}/visionfm_last4_clinical_age/ci95/1"))
S_REL_BIAS = lambda arm_band, col: csv_(F5D, col, {"band_key": arm_band[1], "arm_key": arm_band[0]})


# 7. Rules. R(anchor, printed, kind, source, occ) matches a printed number in
#    the sentence that contains anchor. G(...) rules apply wherever their
#    context pattern matches and no specific rule does.

class Rule:
    def __init__(self, anchor, printed, kind, src, occ=None, ctx=None, sec=None, claim=None):
        self.anchor, self.printed, self.kind, self.src = anchor, printed, kind, src
        self.occ, self.ctx, self.sec, self.claim = occ, ctx, sec, claim
        self.used = 0


# V3.15 defined AUROC, SD and HR at first use and reworded a few sentences without changing a number.
# Anchors written for the earlier wording are also tried against the sentence with these rewordings undone.
V315_EARLIER_WORDING = (
    ("macro area under the receiver operating characteristic curve (AUROC) of 0.703", "macro AUROC of 0.703"),
    ("standard deviation (SD)", "SD"),
    ("hazard ratio (HR) per SD", "hazard ratio per SD"),
    ("five separate missingness patterns", "five separate missingness conditions"),
    ("Across the five patterns, weighted equally", "Across the five conditions, weighted equally"),
    ("retinal-only embedding (Extended Data Fig. 2 and Source Data)", "retinal-only embedding (Extended Data Figs. 1a and 2)"),
    ("c, Percent difference in liver stiffness per SD of a clinical-only BRAN or raw-measurement profile",
     "c, Liver stiffness per SD of a clinical-only profile"),
    ("BRAN did not consistently beat an age-only reference, with higher error for MCV",
     "the model did not consistently beat an age-only reference and had higher error for mean corpuscular volume"),
    ("e, BRAN minus ridge given the same inputs plus 64", "e, BRAN minus ridge models given the same inputs plus 64"),
)


def earlier_wording(sent):
    for new, old in V315_EARLIER_WORDING:
        sent = sent.replace(new, old)
    return sent


# V3.17 shortened the Methods. sentence_aliases.json maps each rewritten number-bearing sentence to
# the V3.16 sentence or sentences it came from, so the rules written for those sentences still apply. It only names
# sentences of V3.17 and later, so it does not touch the ledgers of earlier versions.
_ALIAS_FILE = Path(__file__).resolve().parent / "sentence_aliases.json"
SENTENCE_ALIASES = json.loads(_ALIAS_FILE.read_text(encoding="utf-8")) if _ALIAS_FILE.exists() else {}


def all_wordings(sent):
    return (sent, earlier_wording(sent)) + tuple(SENTENCE_ALIASES.get(sent, ()))


def has_anchor(anchor, sent):
    sents = all_wordings(sent)
    return any(a in s for a in ((anchor,) if isinstance(anchor, str) else anchor) for s in sents)


def norm(p):
    return p.replace("−", "-").lstrip("+").lower()


def R(anchor, printed, kind, src, occ=None, claim=None):
    return Rule(anchor, printed, kind, src, occ=occ, claim=claim)


def G(printed, kind, src, ctx=None, sec=None):
    return Rule(None, printed, kind, src, ctx=ctx, sec=sec)


E, IB, C, P, PV, H, O = "estimate", "interval bound", "count", "percentage", "P value", "hyperparameter", "other"

RULES = [
    # Abstract
    R("In 1,928 AI-READI participants, BRAN detected", "0.703", E, csv_(F2T, "macro_auroc", {"arm": "both"}), claim="native macro AUROC"),
    R(("outperforming four single-modality", "outperformed four single-modality"), "four", C, S_FMS),
    R("(macro AUROC 0.731) and INSPIRE", "0.731", E, S_KN("BRAN")),
    R("(macro AUROC 0.731) and INSPIRE", "0.942", E, S_INS("BRAN + context")),
    # Introduction
    R("it aligned the two modalities", "two", C, enum(["retinal photographs", "routine laboratory tests"])),
    # Fig. 1 legend
    R("contributed to one of the five folds", "five", C, S_FOLDS),
    R("A retinal photograph becomes 384 features", "384", C, S_RET384),
    R("make up 43 values", "43", C, S_43),
    R("BRAN writes a 192-dimensional state", "192", C, S_STATE, occ=1),
    R("BRAN writes a 192-dimensional state", "192", C, S_STATE, occ=2),
    R("BRAN writes a 192-dimensional state", "three", C, S_NBLOCK),
    R("BRAN writes a 192-dimensional state", "64", C, S_BLOCK),
    R("The three small states show", "three", C, enum(["only a retinal photograph", "only clinical values", "both"])),
    R("Native linear heads give 26 condition logits", "26", C, S_26NATIVE),
    R("Native linear heads give 26 condition logits", "nine", C, S_9),
    R("d, Uses of the state in this paper", "26", C, S_26),
    R("d, Uses of the state in this paper", "three", C, S_EXT3),
    # Results, Fig. 2
    R(("We evaluated BRAN's detection of 26 recorded", "We evaluated BRAN's detection of 26 self-reported"), "five", C, S_FOLDS),
    R("the native prediction heads achieved a macro AUROC of 0.703", "0.703", E, csv_(F2T, "macro_auroc", {"arm": "both"}), claim="native macro AUROC"),
    R("the native prediction heads achieved a macro AUROC of 0.703", "0.693", IB, csv_(F2T, "ci95_low", {"arm": "both"})),
    R("the native prediction heads achieved a macro AUROC of 0.703", "0.712", IB, csv_(F2T, "ci95_high", {"arm": "both"})),
    R("the native prediction heads achieved a macro AUROC of 0.703", "1,000", H, S_BOOT_A3),
    R("the native prediction heads achieved a macro AUROC of 0.703", "0.633", E, csv_(F2T, "macro_auroc", {"arm": "retinal"})),
    R("the native prediction heads achieved a macro AUROC of 0.703", "0.687", E, csv_(F2T, "macro_auroc", {"arm": "clinical"})),
    R("increased macro AUROC by 0.016", "0.016", E, csv_(F2G, "mean_paired_auroc_difference", {"contrast": "combined_minus_clinical"})),
    R("increased macro AUROC by 0.016", "0.010", IB, csv_(F2G, "ci95_low", {"contrast": "combined_minus_clinical"})),
    R("increased macro AUROC by 0.016", "0.021", IB, csv_(F2G, "ci95_high", {"contrast": "combined_minus_clinical"})),
    R("increased macro AUROC by 0.016", "0.070", E, csv_(F2G, "mean_paired_auroc_difference", {"contrast": "combined_minus_retinal"})),
    R("increased macro AUROC by 0.016", "0.062", IB, csv_(F2G, "ci95_low", {"contrast": "combined_minus_retinal"})),
    R("increased macro AUROC by 0.016", "0.077", IB, csv_(F2G, "ci95_high", {"contrast": "combined_minus_retinal"})),
    R("Age remained available in all three input settings", "three", C, S_ROUTES),
    R("by 0.145 for glaucoma", "0.145", E, csv_(F2C, "auroc_difference", {"contrast": "combined_minus_clinical", "condition": "Glaucoma"})),
    R("by 0.145 for glaucoma", "0.083", E, csv_(F2C, "auroc_difference", {"contrast": "combined_minus_clinical", "condition": "Cataracts"})),
    R("with gains of 0.038 for hearing", "0.038", E, csv_(F2C, "auroc_difference", {"contrast": "combined_minus_clinical", "condition": "Hearing impairment"})),
    R("with gains of 0.038 for hearing", "0.062", E, csv_(F2C, "auroc_difference", {"contrast": "combined_minus_clinical", "condition": "Digestive problems"})),
] + [
    R("with an increase of 0.011 after adding retinal input", v, k,
      csv_(F2C, col, {"contrast": "combined_minus_clinical", "condition": "Type 2 diabetes"}))
    for v, k, col in (("0.011", E, "auroc_difference"), ("0.004", IB, "ci95_low"), ("0.018", IB, "ci95_high"))
] + [
    R(("lower discrimination for recorded heart attack", "lower discrimination for self-reported heart attack"), v, k,
      csv_(F2C, col, {"contrast": "combined_minus_clinical", "condition": "Heart attack"}))
    for v, k, col in (("-0.024", E, "auroc_difference"), ("-0.045", IB, "ci95_low"), ("-0.005", IB, "ci95_high"))
] + [
    R("The retinal-input route achieved AUROCs of 0.676", v, E, csv_(F2B, "retinal_only_auroc", {"condition": c}))
    for v, c in (("0.676", "Type 2 diabetes"), ("0.690", "Osteoporosis"), ("0.746", "Hearing impairment"))
] + [
    R("Adding the score to logistic models containing age and age squared", v, k, js(AG04[e], key))
    for v, k, e, key in (("0.529", E, "dm2", "auroc_age"), ("0.671", E, "dm2", "auroc_age_plus_retina"),
                         ("0.142", E, "dm2", "difference_age_plus_retina_minus_age"),
                         ("0.112", IB, "dm2", "difference_ci95/0"), ("0.173", IB, "dm2", "difference_ci95/1"),
                         ("0.712", E, "oa", "auroc_age"), ("0.724", E, "oa", "auroc_age_plus_retina"),
                         ("0.012", E, "oa", "difference_age_plus_retina_minus_age"),
                         ("0.002", IB, "oa", "difference_ci95/0"), ("0.022", IB, "oa", "difference_ci95/1"),
                         ("0.761", E, "ear", "auroc_age"), ("0.777", E, "ear", "auroc_age_plus_retina"),
                         ("0.015", E, "ear", "difference_age_plus_retina_minus_age"),
                         ("0.004", IB, "ear", "difference_ci95/0"), ("0.026", IB, "ear", "difference_ci95/1"))
] + [
    # Fig. 2 legend
    R("for 26 self-reported conditions in 1,928 AI-READI development participants (five-fold", "five", C, S_FOLDS),
    R("Whiskers, paired 95% intervals from 1,000 bootstrap draws of participants within folds", "1,000", H, S_BOOT_A3),
    # Results, Fig. 3
    R("We tested BRAN under five separate missingness conditions", "five", C, S_PAT5),
    R("We tested BRAN under five separate missingness conditions", "25%", H, S_RATE["25%"]),
    R("We tested BRAN under five separate missingness conditions", "50%", H, S_RATE["50%"]),
    R("We tested BRAN under five separate missingness conditions", "75%", H, S_RATE["75%"]),
    R("among the five evaluated methods", "five", C, S_ARMS5),
    R("Even with 75% of clinical fields withheld", "75%", H, S_RATE["75%"]),
    R("Even with 75% of clinical fields withheld", "0.667", E, csv_(MFA, "macro_auroc", {"method": "BRAN", "fields_removed_pct": "75"}), claim="BRAN 75% removal"),
    R("Even with 75% of clinical fields withheld", "0.657", IB, csv_(MFA, "ci95_low", {"method": "BRAN", "fields_removed_pct": "75"})),
    R("Even with 75% of clinical fields withheld", "0.676", IB, csv_(MFA, "ci95_high", {"method": "BRAN", "fields_removed_pct": "75"})),
    R("Even with 75% of clinical fields withheld", "0.703", E, csv_(MFA, "macro_auroc", {"method": "BRAN", "fields_removed_pct": "0"}), claim="native macro AUROC"),
    R("Across the five conditions, weighted equally", "five", C, S_PAT5),
] + [
    R(anchor, v, k, csv_(MFD, col, {"comparator": comp_}))
    for anchor, comp_, trip in (
        (("BRAN exceeded gradient boosting by 0.022", "the prespecified primary comparator, by 0.022"), "Gradient boosting", ("0.022", "0.016", "0.029")),
        ("with median imputation by 0.011", "Median imputation", ("0.011", "0.006", "0.017")),
        ("with median imputation by 0.011", "MICE", ("0.013", "0.007", "0.018")),
        ("Late fusion, which averages separate clinical and retinal", "Late fusion", ("0.002", "-0.003", "0.007")))
    for v, k, col in zip(trip, (E, IB, IB), ("estimate", "ci95_low", "ci95_high"))
] + [
    R("BRAN reached a macro AUROC of 0.703, compared with 0.680", v, E,
      csv_(MFA, "macro_auroc", {"method": m, "fields_removed_pct": "0"}),
      claim="native macro AUROC" if m == "BRAN" else None)
    for v, m in (("0.703", "BRAN"), ("0.680", "Gradient boosting"), ("0.695", "Median imputation"),
                 ("0.687", "MICE"), ("0.701", "Late fusion"))
] + [
    R("The paired differences (Source Data), BRAN minus comparator in the same order", v, k,
      (table_row(IF6, "c", {"quantity": "BRAN minus comparator, paired", "arm_or_comparator": arm, "profile": "available"}, col)
       if AUTHOR_TYPE == "external_reference" else
       csv_(MFP, col, {"pattern_key": "available", "contrast_key": f"BRAN_minus_{arm}"},
            verify=table_row(IF6, "c", {"quantity": "BRAN minus comparator, paired", "arm_or_comparator": arm, "profile": "available"}, col))),
      occ=occ)
    for v, k, arm, col, occ in (
        ("0.023", E, "GBM", "estimate", None), ("0.015", IB, "GBM", "ci95_low", None), ("0.031", IB, "GBM", "ci95_high", None),
        ("0.007", E, "MEDIAN_LR", "estimate", 1), ("0.002", IB, "MEDIAN_LR", "ci95_low", None), ("0.013", IB, "MEDIAN_LR", "ci95_high", None),
        ("0.016", E, "MICE_LR", "estimate", None), ("0.010", IB, "MICE_LR", "ci95_low", None), ("0.022", IB, "MICE_LR", "ci95_high", None),
        ("0.001", E, "LATE_FUSION", "estimate", None), ("-0.004", IB, "LATE_FUSION", "ci95_low", None),
        ("0.007", IB, "LATE_FUSION", "ci95_high", 2))
] + [
    # Fig. 3 legend
    R("with 0%, 25%, 50% or 75% of clinical fields removed at random", "0%", H,
      js(AG05, "reference_pattern", fn=lambda v: Decimal(0) if v == "available" else None,
         note="reference pattern 'available' removes no field")),
    R("with 0%, 25%, 50% or 75% of clinical fields removed at random", "25%", H, S_RATE["25%"]),
    R("with 0%, 25%, 50% or 75% of clinical fields removed at random", "50%", H, S_RATE["50%"]),
    R("with 0%, 25%, 50% or 75% of clinical fields removed at random", "75%", H, S_RATE["75%"]),
    R("with 0%, 25%, 50% or 75% of clinical fields removed at random", "four", C, S_COMP4),
    R("Whiskers on BRAN, 95% intervals from 1,000 bootstrap draws", "1,000", H, S_BOOT_AG05),
    R("BRAN minus each comparator in macro AUROC averaged over five patterns", "five", C, S_PAT5),
    R("BRAN minus each comparator in macro AUROC averaged over five patterns", "25%", H, S_RATE["25%"]),
    R("BRAN minus each comparator in macro AUROC averaged over five patterns", "50%", H, S_RATE["50%"]),
    R("BRAN minus each comparator in macro AUROC averaged over five patterns", "75%", H, S_RATE["75%"]),
    R("set apart from the three descriptive contrasts", "three", C, enum(["median imputation", "MICE", "late fusion"])),
] + [
    R("Late fusion led BRAN when the retina was removed", v, k,
      table_row(IF6, "d", {"quantity": "BRAN minus comparator, paired", "arm_or_comparator": "LATE_FUSION", "pattern": "no_retina"}, col))
    for v, k, col in (("-0.012", E, "estimate"), ("-0.016", IB, "ci95_low"), ("-0.007", IB, "ci95_high"))
] + [
    # Results, Fig. 4
    R(("Raw clinical values with age pass through no label-trained encoder", "Raw clinical values with age, which pass through no label-trained encoder"), "0.004", E,
      csv_(ED2, "estimate", {"row": "2"}), claim="raw minus BRAN embedding"),
    R("the combined BRAN embedding achieved a macro AUROC of 0.695", "five", C, S_FOLDS),
] + [
    R("the combined BRAN embedding achieved a macro AUROC of 0.695", v, k, csv_(F3A, col, {"model": m}),
      claim="BRAN embedding macro" if (m == "BRAN embedding" and col == "auroc") else None)
    for v, k, m, col in (("0.695", E, "BRAN embedding", "auroc"), ("0.686", IB, "BRAN embedding", "ci_low"),
                         ("0.705", IB, "BRAN embedding", "ci_high"), ("0.641", E, "RETFound-Green", "auroc"),
                         ("0.644", E, "VisionFM", "auroc"), ("0.640", E, "DINOv3", "auroc"), ("0.663", E, "Labrador", "auroc"))
] + [
    R(anchor, v, k, S_FM_RET[m][i])
    for anchor in ("scored above BRAN's retinal-only embedding (Extended Data Figs.",
                   "scored above BRAN's retinal-only embedding (0.623)")
    for m, trip in (("rg", ("0.018", "0.011", "0.026")), ("dn", ("0.016", "0.009", "0.024")),
                    ("vf", ("0.021", "0.013", "0.030")))
    for i, (v, k) in enumerate(zip(trip, (E, IB, IB)))
] + [
    R(("the newly constructed multimodal models achieved macro AUROCs of 0.692", "These combined models achieved macro AUROCs of 0.692"), v, E,
      csv_(ED1, "auroc", {"model": m, "inputs": "Combined"}))
    for v, m in (("0.692", "RETFound-Green"), ("0.691", "DINOv3"), ("0.694", "Labrador"))
] + [
    R(("The model combining VisionFM embeddings with additional clinical", "The model combining all 3,072 VisionFM features"), "0.668", E,
      csv_(ED1, "auroc", {"model": "VisionFM", "inputs": "Combined"})),
] + [
    R(anchor, v, k, S_VF_COMB[i])
    for anchor in (("The model combining VisionFM embeddings with additional clinical", "The model combining all 3,072 VisionFM features"),
                   "exceeded the full-feature combined VisionFM model by 0.027")
    for i, (v, k) in enumerate((("0.027", E), ("0.018", IB), ("0.036", IB)))
] + [
    # Fig. 4 legend
    R("Paired gains of BRAN over the foundation models ranged from 0.032", "0.032", E,
      csv_(ED2, "estimate", {"row": "1"}, note="minimum of the four paired gains (Labrador)")),
    R("Paired gains of BRAN over the foundation models ranged from 0.032", "0.056", E,
      comp("aggregate", "BRAN_FIGURES_FINAL_2026-12-12/aggregates/" + CORE,
           f"{PAIRED} max delta over retfound_green_age, dinov3_generic_age, visionfm_last4_age, labrador_clinical_age",
           _core(PAIRED, lambda d: max(D(d[a]["delta"]) for a in ("retfound_green_age", "dinov3_generic_age",
                                                                  "visionfm_last4_age", "labrador_clinical_age"))),
           note="maximum is DINOv3")),
    R("Bars start at 0.50, the AUROC expected from random ranking", "0.50", O, design("AUROC of a random ranking", 0.5)),
    R("c, Macro AUROC by condition family for BRAN, the three image", "three", C, S_IMG_FMS),
    R("In eye conditions the image models scored 0.717", "0.717", E, csv_(F4C, "auroc", {"family_key": "eye"}, "min")),
    R("In eye conditions the image models scored 0.717", "0.719", E, csv_(F4C, "auroc", {"family_key": "eye"}, "max")),
    R("In eye conditions the image models scored 0.717", "0.703", E,
      csv_(F3C, "auroc", {"family": "Eye", "arm": "BRAN embedding"},
           note="Source Data stores this family value at three decimals only (PROVENANCE gap 3)",
           verify=js(AG03, "results/absolute/groups/eye/arms/bran_combined_state/auroc"))),
    R("In eye conditions the image models scored 0.717", "0.724", E,
      csv_(F3C, "auroc", {"family": "Cardiometabolic and vascular", "arm": "BRAN embedding"},
           note="Source Data stores this family value at three decimals only (PROVENANCE gap 3)",
           verify=js(AG03, "results/absolute/groups/cardiometabolic_vascular/arms/bran_combined_state/auroc"))),
    R("In eye conditions the image models scored 0.717", "0.621", E, csv_(F4C, "auroc", {"family_key": "cardiometabolic_vascular"}, "min")),
    R("In eye conditions the image models scored 0.717", "0.628", E, csv_(F4C, "auroc", {"family_key": "cardiometabolic_vascular"}, "max")),
    R("In eye conditions the image models scored 0.717", "0.727", E,
      csv_(F3C, "auroc", {"family": "Cardiometabolic and vascular", "arm": "Raw clinical values + age"},
           note="Source Data stores this family value at three decimals only (PROVENANCE gap 3)",
           verify=js(AG03, "results/absolute/groups/cardiometabolic_vascular/arms/raw_clinical_age/auroc"))),
    R("Error bars in a and c show marginal 95% intervals from 1,000", "1,000", H, S_BOOT_AG03),
    # Results, Fig. 5
    R("Among 1,883 AI-READI participants with complete CBC", "1,883", C,
      js(AG06, "populations/cbc_cohort/coverage_of_paired_development_people/supported")),
] + [
    R("Mean absolute error (MAE) was 0.925 g/dL", v, k, csv_(CBM, col, {"value_key": vk, "setting_key": "bran_with_retina"}))
    for vk, trip in (("hemoglobin", ("0.925", "0.889", "0.960")), ("hematocrit", ("2.656", "2.562", "2.751")),
                     ("white_cells", ("1.270", "1.219", "1.324")), ("platelets", ("48.312", "46.464", "50.056")))
    for v, k, col in zip(trip, (E, IB, IB), ("mae", "mae_ci_low", "mae_ci_high"))
] + [
    R("MAE point estimates were lower than training-median imputation for all nine", "nine", C,
      csv_(CBM, "mae_ratio_to_training_median", {"setting_key": "bran_with_retina"},
           agg=lambda rows: Decimal(sum(1 for r in rows if D(r["mae_ratio_to_training_median"]) < 1)),
           note="count of the nine values whose BRAN-with-retina MAE ratio to training median is below 1")),
] + [
    R("Correlations between estimated and measured values were highest for hemoglobin", v, k,
      csv_(F5C, col, {"value_key": vk, "arm_key": "bran_i_cbc_hidden_with_retina"}))
    for vk, trip in (("hemoglobin", ("0.553", "0.516", "0.587")), ("hct", ("0.517", "0.483", "0.547")),
                     ("mcv", ("0.274", "0.228", "0.319")))
    for v, k, col in zip(trip, (E, IB, IB), ("pearson_r", "ci95_low", "ci95_high"))
] + [
    R("Ridge regression given the same clinical values, 64 retinal components and age reached", "64", H,
      design("ridge comparator arm ridge_noncbc_pca64_age", 64, path=SD.name + "/" + F5C, key="arm_key ridge_noncbc_pca64_age")),
    R("Ridge regression given the same clinical values, 64 retinal components and age reached", "0.574", E,
      csv_(F5C, "pearson_r", {"value_key": "hemoglobin", "arm_key": "ridge_noncbc_pca64_age"})),
    R("Ridge regression given the same clinical values, 64 retinal components and age reached", "0.547", E,
      csv_(F5C, "pearson_r", {"value_key": "hct", "arm_key": "ridge_noncbc_pca64_age"})),
    R("Ridge regression given the same clinical values, 64 retinal components and age reached", "0.453", E,
      csv_(F5C, "pearson_r", {"value_key": "rbc", "arm_key": "ridge_noncbc_pca64_age"})),
    R("Ridge regression given the same clinical values, 64 retinal components and age reached", "0.452", E,
      csv_(F5C, "pearson_r", {"value_key": "rbc", "arm_key": "bran_i_cbc_hidden_with_retina"})),
    R("Ridge regression given the same clinical values, 64 retinal components and age reached", "six", C,
      comp("source_csv", SD.name + "/" + F5C, "count of MCV, MCH, MCHC, RDW, WBC, platelets with ridge r below BRAN-with-retina r",
           _ridge_lower_r)),
    R("Mean estimates rose with measured hemoglobin across seven bands", "seven", C, S_KBANDS),
    R("Mean estimates rose with measured hemoglobin across seven bands", "12.920", E,
      csv_(F5D, "mean_estimated_g_dl", {"band_key": "below_11", "arm_key": "bran_i_cbc_hidden_with_retina"})),
    R("Mean estimates rose with measured hemoglobin across seven bands", "10.306", E,
      csv_(F5D, "mean_measured_g_dl", {"band_key": "below_11", "arm_key": "bran_i_cbc_hidden_with_retina"})),
    R("Mean estimates rose with measured hemoglobin across seven bands", "14.852", E,
      csv_(F5D, "mean_estimated_g_dl", {"band_key": "16_and_above", "arm_key": "bran_i_cbc_hidden_with_retina"})),
    R("Mean estimates rose with measured hemoglobin across seven bands", "16.680", E,
      csv_(F5D, "mean_measured_g_dl", {"band_key": "16_and_above", "arm_key": "bran_i_cbc_hidden_with_retina"})),
    R("Mean estimates rose with measured hemoglobin across seven bands", "13.847", E,
      csv_(F5D, "mean_estimated_g_dl", {"arm_key": "ref_iv_age_only"}, "min")),
    R("Mean estimates rose with measured hemoglobin across seven bands", "13.851", E,
      csv_(F5D, "mean_estimated_g_dl", {"arm_key": "ref_iv_age_only"}, "max")),
] + [
    R("so the lowest band was overestimated by 2.614", v, k,
      csv_(F5D, col, {"band_key": "below_11", "arm_key": "bran_i_cbc_hidden_with_retina"}))
    for v, k, col in (("2.614", E, "mean_bias_g_dl"), ("2.299", IB, "bias_ci95_low"), ("2.915", IB, "bias_ci95_high"))
] + [
    R("so the lowest band was overestimated by 2.614", "four", C,
      comp("source_csv", SD.name + "/" + F5D, "count of consecutive lowest bands where ridge MAE is below BRAN-with-retina MAE",
           _ridge_lower_mae_lowest_bands)),
] + [
    R("For hemoglobin, the reduction was 0.039 g/dL", v, k,
      table_row(IF4, "h", {"element": "haemoglobin MAE, with minus without retina, g/dL",
                           "setting": "development, cohort with retina"}, col, NEG))
    for v, k, col in (("0.039", E, "estimate"), ("0.019", IB, "ci95_high"), ("0.059", IB, "ci95_low"))
] + [
    R(("the five-fold ensemble showed a reduction of 0.0615", "five-fold ensemble showed a reduction of 0.0615"), "five", C, S_FOLDS),
] + [
    R(("the five-fold ensemble showed a reduction of 0.0615", "five-fold ensemble showed a reduction of 0.0615"), v, k, js(AG10, key, NEG,
      note="aggregate releases this contrast at four decimals"))
    for v, k, key in (("0.0615", E, "results/S2_hb_from_eye/ensemble/difference_eye_minus_no_eye"),
                      ("0.0275", IB, "results/S2_hb_from_eye/ensemble/ci95/1"),
                      ("0.0979", IB, "results/S2_hb_from_eye/ensemble/ci95/0"))
] + [
    # Fig. 5 legend
    R("in at least 1,880 AI-READI development participants with a complete CBC", "1,880", C,
      csv_(CBM, "n_at_least", {"value_key": "hemoglobin", "setting_key": "bran_with_retina"},
           note="released lower bound, floored to 20")),
    R("in at least 1,880 AI-READI development participants with a complete CBC", "1,000", H, S_BOOT_AG06),
    R("one reference interval applies to women and men for the other six values", "six", C,
      csv_(CRI, "sex_key", {"sex_key": "both"}, agg=lambda rows: Decimal(len(rows)))),
    R("The dashed gray line at 1 marks the training median", "1", O, design("ratio of a method's MAE to itself", 1)),
    R("c, Pearson correlation between measured and estimated values", "64", H,
      design("ridge comparator arm ridge_noncbc_pca64_age", 64, path=SD.name + "/" + F5C, key="arm_key ridge_noncbc_pca64_age")),
    R("Error bars, 95% CI from 1,000 paired bootstrap draws of participants within outer folds", "1,000", H, S_BOOT_AG06),
    R("d, Mean estimated against mean measured hemoglobin", "64", H,
      design("ridge comparator arm ridge_noncbc_pca64_age", 64, path=SD.name + "/" + F5D, key="arm_key ridge_noncbc_pca64_age")),
    R("the lower reference limit for women (12 g/dL)", "12", O, csv_(CRI, "reference_low", {"value_key": "hemoglobin", "sex_key": "female"})),
    R("Estimates in the four lowest bands sit above", "four", C,
      comp("source_csv", SD.name + "/" + F5D, "count of bands with positive BRAN-with-retina mean bias", lambda: _bands(lambda b: b > 0))),
    R("Estimates in the four lowest bands sit above", "three", C,
      comp("source_csv", SD.name + "/" + F5D, "count of bands with negative BRAN-with-retina mean bias", lambda: _bands(lambda b: b < 0))),
    R(("Error bars, 95% CI of the band mean estimate from 1,000", "the 95% CI of the mean difference between estimated and measured hemoglobin, from 1,000"), "1,000", H, S_BOOT_AG06),
    R("A separately fitted quantile model raised interval coverage below 12", "12", O, S_HB12),
] + [
    R("A separately fitted quantile model raised interval coverage below 12", v, k,
      table_row(IF4, "f", {"element": "coverage below 12 g/dL", "arm": arm, "field_or_setting": "with retina"}, col, X100,
                note="locked Source Data at three decimals of a proportion, from AG09 (quantile Q4 aggregate)"))
    for v, k, arm, col in (("48.8%", P, "native", "estimate"), ("61.0%", P, "quantile", "estimate"),
                           ("48.9", IB, "quantile", "ci95_low"), ("71.4%", IB, "quantile", "ci95_high"))
] + [
    R("adding the retina changed hemoglobin MAE by", v, k, js(AG10, key, note="aggregate releases this contrast at four decimals"))
    for v, k, key in (("-0.0343", E, "results/S2_hb_from_eye/fold0_sensitivity/difference_eye_minus_no_eye"),
                      ("-0.0755", IB, "results/S2_hb_from_eye/fold0_sensitivity/ci95/0"),
                      ("0.0055", IB, "results/S2_hb_from_eye/fold0_sensitivity/ci95/1"))
] + [
    R("The gain in referral net benefit from adding the retina", "0.10", H,
      js(AG08, "cutoffs/below_12/prespecified_claims/threshold")),
] + [
    R("The gain in referral net benefit from adding the retina", v, k,
      js(AG08, "cutoffs/below_12/contrasts/eye_plus_remaining_minus_remaining_no_eye/probability_models/"
               "logistic_recalibration/delta_net_benefit/0.10/" + key,
         note="aggregate releases net benefit at three decimals"))
    for v, k, key in (("0.007", E, "value"), ("0.001", IB, "ci95/0"), ("0.014", IB, "ci95/1"))
] + [
    R("The gain in referral net benefit from adding the retina", v, k, js(AG10, key, note="aggregate releases at four decimals"))
    for v, k, key in (("-0.0143", E, "results/S3_low_hb_net_benefit/fold0_deployed_estimand/difference_eye_minus_no_eye"),
                      ("-0.0304", IB, "results/S3_low_hb_net_benefit/fold0_deployed_estimand/ci95/0"),
                      ("-0.0003", IB, "results/S3_low_hb_net_benefit/fold0_deployed_estimand/ci95/1"),
                      ("0.0078", E, "results/S3_low_hb_net_benefit/ensemble_descriptive/difference_eye_minus_no_eye"),
                      ("-0.0069", IB, "results/S3_low_hb_net_benefit/ensemble_descriptive/ci95/0"),
                      ("0.0238", IB, "results/S3_low_hb_net_benefit/ensemble_descriptive/ci95/1"))
] + [
    R("The gain in referral net benefit from adding the retina", "five", C, S_FOLDS),
] + [
    R("the model did not consistently beat an age-only reference and had higher error", v, k,
      csv_(CBR, col, {"value_key": vk, "contrast_key": "retina_and_age_minus_age_only"}))
    for vk, trip in (("mcv", ("0.127", "0.064", "0.188")), ("platelets", ("1.838", "1.164", "2.545")))
    for v, k, col in zip(trip, (E, IB, IB), ("difference", "difference_ci_low", "difference_ci_high"))
] + [
    # Results, Fig. 6
    R("to address four exploratory clinical questions", "four", C,
      enum(["condition profiles", "groups within obesity", "liver stiffness", "distance from health and mortality"])),
    R(("First, we examined how 25 recorded conditions", "First, we examined how 25 self-reported conditions"), "25", C, S_AG12_25),
    R("The corresponding networks contained six, four and four", "six", C,
      comp("source_csv", SD.name + "/fig5a_nodes.csv", "distinct community where network=clinical", lambda: _communities("clinical"))),
    R("The corresponding networks contained six, four and four", "four", C,
      comp("source_csv", SD.name + "/fig5a_nodes.csv", "distinct community where network=retinal", lambda: _communities("retinal")), occ=1),
    R("The corresponding networks contained six, four and four", "four", C,
      comp("source_csv", SD.name + "/fig5a_nodes.csv", "distinct community where network=both", lambda: _communities("both")), occ=2),
    R("Among 300 evaluable condition pairs", "300", C, S_300),
] + [
    R(anchor, v, k, src)
    for anchor in ("Their cosine similarity changed from", "The heavy black curve marks digestive problems and obesity")
    for v, k, src in (("-0.506", E, _pair_ci("mhoccur_gi", "mhoccur_obs", "clin")),
                      ("0.011", E, _pair_ci("mhoccur_gi", "mhoccur_obs", "both")),
                      ("0.518", E, csv_("fig5a_highlighted_pair.csv", "cosine_change", {"source": "Digestive problems"})),
                      ("0.003", IB, _pair_ci("mhoccur_gi", "mhoccur_obs", "lo")),
                      ("1.032", IB, _pair_ci("mhoccur_gi", "mhoccur_obs", "hi")))
] + [
    R(("The group with intermediate mean BMI had the highest mean", "differed in mean continuous glucose monitoring value in a way not ordered by BMI"), v, E,
      csv_("fig5b_groups.csv", col, {"group": g}, verify=tsv(AG14, {"role": "evaluation", "route": "combined",
                                                                    "combined_reference_group": gi, "measure": m}, "mean")))
    for v, g, gi, col, m in (("138.58", "Group C", "2", "mean_cgm_glucose", "raw_cgm"), ("35.16", "Group C", "2", "mean_bmi", "bmi"),
                             ("133.82", "Group B", "1", "mean_cgm_glucose", "raw_cgm"), ("38.50", "Group B", "1", "mean_bmi", "bmi"))
] + [
    R(("reduced the group-membership log-loss point estimate by 0.1551", "did not clearly improve recovery of the group labels (log-loss reduction 0.1551"), v, k, tsv(AG15, {"contrast": "G"}, col,
      note="fig5b_recovery.csv gives 0.5791 minus 0.4240 for the same arm, which equals the point estimate"))
    for v, k, col in (("0.1551", E, "mean_logloss_reduction"), ("-0.0279", IB, "ci95_low"), ("0.3297", IB, "ci95_high"))
] + [
    R("Among 4,506 participants, each discovery SD", "4,506", C, tsv(AG17, {"slot": "bran_stiffness"}, "n")),
    R("Among 4,506 participants, each discovery SD", "6.08%", E,
      csv_("fig5c_liver.csv", "pct_difference", {"adjustment": "Base adjustment", "profile": "BRAN"},
           verify=tsv(AG17, {"slot": "bran_stiffness"}, "estimate"))),
    R("Among 4,506 participants, each discovery SD", "98.75%", H, S_9875),
    R("Among 4,506 participants, each discovery SD", "3.01", IB,
      csv_("fig5c_liver.csv", "ci_low", {"adjustment": "Base adjustment", "profile": "BRAN"},
           verify=tsv(AG17, {"slot": "bran_stiffness"}, "ci_98_75_low"))),
    R("Among 4,506 participants, each discovery SD", "9.24%", IB,
      csv_("fig5c_liver.csv", "ci_high", {"adjustment": "Base adjustment", "profile": "BRAN"},
           verify=tsv(AG17, {"slot": "bran_stiffness"}, "ci_98_75_high"))),
    R("Among 4,506 participants, each discovery SD", "0.00017", PV, tsv(AG17, {"slot": "bran_stiffness"}, "p_holm")),
] + [
    R("A matched raw-measurement profile was also associated with stiffness", v, k,
      csv_("fig5c_liver.csv", col, {"adjustment": "Base adjustment", "profile": "Raw measurements"},
           verify=tsv(AG17, {"slot": "raw_stiffness"}, vcol)))
    for v, k, col, vcol in (("2.62%", E, "pct_difference", "estimate"), ("1.08", IB, "ci_low", "ci_98_75_low"),
                            ("4.18%", IB, "ci_high", "ci_98_75_high"))
] + [
    R("In a post hoc subset of 4,416 participants", "4,416", C, tsv(AG18, {"slot": "bran_extended"}, "n")),
    R("In a post hoc subset of 4,416 participants", "6.40%", E, tsv(AG18B, {"slot": "bran_base"}, "point_percent_difference")),
] + [
    R("In a post hoc subset of 4,416 participants", v, k,
      csv_("fig5c_liver.csv", col, {"adjustment": "Liver tests added", "profile": "BRAN"},
           verify=tsv(AG18, {"slot": "bran_extended"}, vcol)))
    for v, k, col, vcol in (("3.56%", E, "pct_difference", "estimate_percent_difference"),
                            ("0.70", IB, "ci_low", "ci_98_75_low_percent_difference"),
                            ("6.51%", IB, "ci_high", "ci_98_75_high_percent_difference"))
] + [
    R("In a post hoc subset of 4,416 participants", "0.0070", PV, tsv(AG18, {"slot": "bran_extended"}, "p_holm")),
    R("The raw-profile association decreased from 4.40%", "4.40%", E, tsv(AG18B, {"slot": "raw_base"}, "point_percent_difference")),
] + [
    R("The raw-profile association decreased from 4.40%", v, k,
      csv_("fig5c_liver.csv", col, {"adjustment": "Liver tests added", "profile": "Raw measurements"},
           verify=tsv(AG18, {"slot": "raw_extended"}, vcol)))
    for v, k, col, vcol in (("1.14%", E, "pct_difference", "estimate_percent_difference"),
                            ("-1.50", IB, "ci_low", "ci_98_75_low_percent_difference"),
                            ("3.84%", IB, "ci_high", "ci_98_75_high_percent_difference"))
] + [
    R("In NHANES 1999–2004 participants aged 40–79 years", "40", O,
      textrx(AG19P, r"exact age (\d+) to (\d+)", group=1, note="run protocol, population_part_h")),
    R("In NHANES 1999–2004 participants aged 40–79 years", "79", O,
      textrx(AG19P, r"exact age (\d+) to (\d+)", group=2, note="run protocol, population_part_h")),
] + [
    R(anchor, v, k, js(AG19, f"result/outcomes/part_h/endpoints/all_cause/models/{model}/{col}",
                         note="aggregate releases hazard ratios at four decimals"))
    for anchor, model, trip in (
        ("the hazard ratio per SD of distance was 1.375", "base/bran_reference_distance_per_sd", ("1.375", "1.324", "1.428")),
        ("The association persisted after adding 19 laboratory", "base_plus_raw_labs/bran_reference_distance_per_sd", ("1.221", "1.135", "1.313")),
        ("Raw laboratory distance was also associated with mortality", "raw_comparator_base/raw_reference_distance_per_sd", ("1.373", "1.314", "1.434")),
        ("In a separate model containing both distances", "bran_and_raw_comparator_base/bran_reference_distance_per_sd", ("1.298", "1.179", "1.429")))
    for v, k, col in zip(trip, (E, IB, IB), ("ratio", "ci95_low", "ci95_high"))
] + [
    R("The association persisted after adding 19 laboratory", "19", C, S_LAB19),
    # Fig. 6 legend
    R("a, Profiles of 25 conditions in AI-READI development participants under three", "25", C, S_AG12_25),
    R("a, Profiles of 25 conditions in AI-READI development participants under three", "three", C,
      js(AG12, "routes", fn=len)),
    R("Gray lines link each profile to its three most similar profiles", "three", H,
      js(AG12, "declarations/edge_rule", fn=lambda s: Decimal(3) if "top3" in s else None)),
    R("Gray lines link each profile to its three most similar profiles", "two", C,
      design("any two of the three networks", 2)),
    R("No pair lost similarity, and all eight pairs tested after", "eight", C,
      comp("aggregate", AG13, "count of the eight post hoc pairs whose simultaneous95_ci includes zero",
           _posthoc_including_zero)),
    R("b, Exploratory groups among participants with obesity, built from 33 blood", "33", C, S_33),
    R("The grouping failed its stability requirement (median adjusted Rand index", "0.6561", E,
      tsv(AG16, {"role": "evaluation"}, "full_pipeline_ari_q500")),
    R("The grouping failed its stability requirement (median adjusted Rand index", "0.75", H,
      code("analysis/obesity_groups/bran_r7_obesity_modality_v1.py", r"MIN_STABILITY_MEDIAN = ([0-9.]+)")),
    R("conditional 98.75% intervals, for the BRAN profile", "98.75%", H, S_9875),
    R("The second pair of points adds platelet count", "4,416", C, tsv(AG18, {"slot": "bran_extended"}, "n")),
    R("d, All-cause mortality per SD of distance from a healthy reference", "19", C, S_LAB19),
    R("Points, 100 × (hazard ratio − 1)", "100", O, design("scale of the plotted percentage", 100)),
    R("Points, 100 × (hazard ratio − 1)", "1", O, design("hazard ratio of no association", 1)),
] + [
    R("Raw laboratory distance alone gave +37.3%", v, k,
      js(AG19, f"result/outcomes/part_h/endpoints/all_cause/models/raw_comparator_base/raw_reference_distance_per_sd/{col}", HRPCT))
    for v, k, col in (("37.3%", E, "ratio"), ("31.4", IB, "ci95_low"), ("43.4", IB, "ci95_high"))
] + [
    R("Raw laboratory distance alone gave +37.3%", "1.632", E,
      js(AG20, "result/outcomes/part_d/exposures/bran_reference_distance/endpoints/all_cause/models/raw_analog_base/raw_reference_distance_per_sd/ratio")),
    R("Raw laboratory distance alone gave +37.3%", "1.541", E,
      js(AG20, "result/outcomes/part_d/exposures/bran_reference_distance/endpoints/all_cause/models/base/bran_reference_distance_per_sd/ratio")),
    # Results, external cohorts
    R("We tested BRAN in three external cohorts", "three", C, S_EXT3),
    R("AI-READI and six single-modality sources", "six", C, S_SRC6),
    R(("we fitted readouts in 10,620 adults", "we fitted readouts in at least 10,620 adults"), "10,620", C, S_K10620),
    R(("we fitted readouts in 10,620 adults", "we fitted readouts in at least 10,620 adults"), "5,600", C, S_K5600),
    R(("we fitted readouts in 10,620 adults", "we fitted readouts in at least 10,620 adults"), "17", C, S_K17),
    R(("Across seven conditions, macro AUROC was 0.731", "Across seven self-reported diagnoses, macro AUROC was 0.731"), "seven", C, S_K7),
    R(("Across seven conditions, macro AUROC was 0.731", "Across seven self-reported diagnoses, macro AUROC was 0.731"), "0.731", E, S_KN("BRAN")),
    R(("Across seven conditions, macro AUROC was 0.731", "Across seven self-reported diagnoses, macro AUROC was 0.731"), "0.720", IB, S_KN("BRAN", "ci95_low")),
    R(("Across seven conditions, macro AUROC was 0.731", "Across seven self-reported diagnoses, macro AUROC was 0.731"), "0.741", IB, S_KN("BRAN", "ci95_high")),
    R(("Across seven conditions, macro AUROC was 0.731", "Across seven self-reported diagnoses, macro AUROC was 0.731"), "half", H,
      table_row(IF6, "e", {"block": "survey-weighted macro AUROC", "arm_or_comparator": "bran_state_logistic", "pattern": "drop50"},
                "pattern_label", note="pattern drop50", tf=None) if False else design("KNHANES pattern drop50", 0.5, path=AG21, key="pattern drop50")),
    R(("exceeding mask-trained gradient boosting by 0.009", "noninferiority criterion against mask-trained gradient boosting (difference 0.009"), "0.009", E, S_KN("vs gradient boosting")),
    R(("exceeding mask-trained gradient boosting by 0.009", "noninferiority criterion against mask-trained gradient boosting (difference 0.009"), "0.001", IB, S_KN("vs gradient boosting", "ci95_low")),
    R(("exceeding mask-trained gradient boosting by 0.009", "noninferiority criterion against mask-trained gradient boosting (difference 0.009"), "0.018", IB, S_KN("vs gradient boosting", "ci95_high")),
    R(("exceeding mask-trained gradient boosting by 0.009", "noninferiority criterion against mask-trained gradient boosting (difference 0.009"), "0.000", E, S_KN("vs raw logistic")),
    R(("exceeding mask-trained gradient boosting by 0.009", "noninferiority criterion against mask-trained gradient boosting (difference 0.009"), "-0.005", IB, S_KN("vs raw logistic", "ci95_low")),
    R(("exceeding mask-trained gradient boosting by 0.009", "noninferiority criterion against mask-trained gradient boosting (difference 0.009"), "0.006", IB, S_KN("vs raw logistic", "ci95_high")),
    R("predicted postoperative hospital mortality with an AUROC of 0.942", "0.942", E, S_INS("BRAN + context")),
    R("predicted postoperative hospital mortality with an AUROC of 0.942", "0.917", IB, S_INS("BRAN + context", "ci95_low")),
    R("predicted postoperative hospital mortality with an AUROC of 0.942", "0.964", IB, S_INS("BRAN + context", "ci95_high")),
    R("This exceeded context alone, which achieved 0.869", "0.869", E, S_INS("Context")),
    R("This exceeded context alone, which achieved 0.869", "0.073", E, S_INS("vs context")),
    R("This exceeded context alone, which achieved 0.869", "0.034", IB, S_INS("vs context", "ci95_low")),
    R("This exceeded context alone, which achieved 0.869", "0.116", IB, S_INS("vs context", "ci95_high")),
    R("Raw blood measurements combined with context also performed well", "0.930", E, S_INS("Blood tests + context")),
    R("using up to seven routine chemistry values", "seven", C, S_HIRID7),
    R("It estimated hemoglobin with an MAE of 2.619", "2.619", E, csv_(EXD, "estimate", {"label": "BRAN", "group": "Direct use"})),
    R("It estimated hemoglobin with an MAE of 2.619", "2.31", E,
      csv_(EXD, "bias_g_dl", {"label": "BRAN", "group": "Direct use"},
           verify=js(AG23, "rows/2/estimate", note="H5 report row native_signed_bias, R7, overall"))),
    R(("BRAN embeddings matched raw measurements (MAE 1.633", "BRAN embeddings and raw measurements gave similar errors (MAE 1.633"), "1.633", E, csv_(EXD, "estimate", {"label": "BRAN + ridge"})),
    R(("BRAN embeddings matched raw measurements (MAE 1.633", "BRAN embeddings and raw measurements gave similar errors (MAE 1.633"), "1.634", E, csv_(EXD, "estimate", {"label": "Raw inputs + ridge"})),
    R(("BRAN embeddings matched raw measurements (MAE 1.633", "BRAN embeddings and raw measurements gave similar errors (MAE 1.633"), "-0.001", E, csv_(EXD, "estimate", {"label": "vs raw inputs + ridge"})),
    R(("BRAN embeddings matched raw measurements (MAE 1.633", "BRAN embeddings and raw measurements gave similar errors (MAE 1.633"), "-0.007", IB, csv_(EXD, "ci95_low", {"label": "vs raw inputs + ridge"})),
    R(("BRAN embeddings matched raw measurements (MAE 1.633", "BRAN embeddings and raw measurements gave similar errors (MAE 1.633"), "0.004", IB, csv_(EXD, "ci95_high", {"label": "vs raw inputs + ridge"})),
    # Discussion
    R("BRAN detected 26 conditions with a macro AUROC of 0.703 (Fig. 3a)", "0.703", E,
      csv_(MFA, "macro_auroc", {"method": "BRAN", "fields_removed_pct": "0"}), claim="native macro AUROC"),
    R(("When 75% of clinical fields were removed, macro AUROC fell only to 0.667", "When 75% of clinical fields were removed, macro AUROC fell to 0.667"), "75%", H, S_RATE["75%"]),
    R(("When 75% of clinical fields were removed, macro AUROC fell only to 0.667", "When 75% of clinical fields were removed, macro AUROC fell to 0.667"), "0.667", E,
      csv_(MFA, "macro_auroc", {"method": "BRAN", "fields_removed_pct": "75"}), claim="BRAN 75% removal"),
    R("This robustness held across external populations", "0.731", E, S_KN("BRAN")),
    R("This robustness held across external populations", "seven", C, S_K7),
    R("This robustness held across external populations", "three", C,
      js(AG21, "results/screening/macro/all/primary_three_pattern_average/patterns", fn=len)),
    R("This robustness held across external populations", "0.942", E, S_INS("BRAN + context")),
    R("over up to 20 years of follow-up", "20", O,
      uns("No aggregate stores maximum follow-up. AG19 stores median follow-up of 200 months, rounded "
          "(result/outcomes/part_h/median_followup_months_rounded). Examinations from 1999 with linkage to 31 December "
          "2019 allow follow-up beyond 20 years")),
    R("over up to 20 years of follow-up", "19", C, S_LAB19),
    # Methods, study populations
    R("which we divided into five participant-disjoint outer folds", "five", C, S_FOLDS),
    R("Six further sources entered training", "six", C, S_SRC6),
    R("Three external cohorts did not contribute", "three", C, S_EXT3),
    # Methods, architecture
    R("The clinical input comprises 43 continuous measurements", "43", C, S_43CODE),
    R("Thirty-three come from blood tests", "thirty-three", C, S_33),
    R("Thirty-three come from blood tests", "nine", C,
      code("research/bran_clinical_semantics_v1.py", r"CBC_FIELDS = \(([^)]*)\)", conv=lambda s: Decimal(len(s.split(","))))),
    R("Age enters as seven features", "seven", C, S_AGE7),
    R("enters as a 384-dimensional feature vector", "384", C, S_RET384),
    R("for eight epochs on 115,273 images", "eight", H,
      code("research/patient_atlas_eye_contracts.py", r'"epochs": (\d+)')),
    R("for eight epochs on 115,273 images", "115,273", C,
      code("research/patient_atlas_eye_contracts.py", r"EXPECTED_SOURCE_COUNTS = \{(.*?)\}",
           conv=lambda s: Decimal(sum(int(x) for x in re.findall(r": (\d+)", s))),
           note="sum of brset, drunified, jsiec and odir counts")),
    R("(dr_unified_v2, 92,501 images)", "92,501", C, code("research/patient_atlas_eye_contracts.py", r'"drunified": (\d+)')),
    R("Each photograph was encoded at 224 pixels", "224", H,
      code("research/run_bran_retinal_extraction_v1.py", r'inf\["resolution_pixels"\] == (\d+)')),
    R("The encoder produces a 192-dimensional state", "192", C, S_STATE),
    R("The encoder produces a 192-dimensional state", "three", C, S_NBLOCK),
    R("The encoder produces a 192-dimensional state", "64", C, S_BLOCK),
    R("Two native heads read the posterior mean", "two", C, enum(["condition head", "CBC head"])),
    R("A linear head with a sigmoid output gives probabilities for 26", "26", C, S_26NATIVE),
    R("A linear head with a sigmoid output gives probabilities for 26", "nine", C, S_9),
    R("During training BRAN reconstructed clinical values", "26", C, S_26NATIVE),
    R("Analyses that needed one shared embedding used a single encoder", "fold 0", O, S_FOLD0_NET),
    R("Analyses that needed one shared embedding used a single encoder", "fold 4", O, S_FOLD4_LIVER),
    # Methods, detection
    R("A condition was analyzed only if it had at least 20 cases", "20", H, ifjs(A3, "parameters/minimum_class_support"), occ=1),
    R("A condition was analyzed only if it had at least 20 cases", "20", H, ifjs(A3, "parameters/minimum_class_support"), occ=2),
    R("and the remaining ten conditions", "ten", C, js(AG03, "results/amendment_1/condition_groups/other", fn=len)),
    R("Age was available in all three settings", "three", C, S_ROUTES),
    R("for the three conditions detected from the retina alone", "three", C, enum(["hearing impairment", "osteoporosis", "type 2 diabetes"],
      note="one AG04 result file per condition")),
    R("Both were fitted on four folds and scored on the fifth", "four", C, ifjs(A3, "parameters/folds", fn=lambda v: v - 1)),
    R("pooling sites with fewer than 20 participants", "20", H,
      code("analysis/age_check/BRAN_HEARING_AGE_CHECK_2026-11-06/run_check_site.py", r"def onehot\(values, floor=(\d+)\)")),
    R("We compared BRAN with four foundation models", "four", C, S_FMS),
    R("RETFound-Green (v0.1 weights, 392 pixels)", "392", H, code("research/patient_atlas_retfound_green.py", r"INPUT_SIZE = (\d+)")),
    R("RETFound-Green (v0.1 weights, 392 pixels)", "256", H, code("research/patient_atlas_foundation_adapters.py", r"DINO_INPUT_SIZE = (\d+)")),
    R("RETFound-Green (v0.1 weights, 392 pixels)", "384", C, js(AG03, "layout/rep_widths", fn=lambda v: dict(v)["retfound_green"] if dict(v)["retfound_green"] == dict(v)["dinov3_generic"] else None)),
    R("RETFound-Green (v0.1 weights, 392 pixels)", "224", H, code("research/patient_atlas_visionfm.py", r"INPUT_SIZE = (\d+)")),
    R("RETFound-Green (v0.1 weights, 392 pixels)", "four", H, design("VisionFM last four layers, arm visionfm_last4", 4, path=AG03, key="arm visionfm_last4")),
    R("RETFound-Green (v0.1 weights, 392 pixels)", "3,072", C, js(AG03, "layout/rep_widths", fn=lambda v: dict(v)["visionfm_last4"])),
    R("Labrador received up to 31 laboratory values", "31", C, S_31),
    R("Labrador received up to 31 laboratory values", "1,024", C, js(AG03, "layout/rep_widths", fn=lambda v: dict(v)["labrador"])),
    R("with the penalty tuned by inner five-fold cross-validation", "five", H,
      js(AG03, "parameters/mlp/selection", fn=lambda s: Decimal(5) if "five authenticated inner folds" in s else None,
         note="the run records five inner folds shared with the tuned benchmark")),
    R("also reports combined models reduced to 64 principal components", "64", H, js(AG03, "layout/pca_dims", fn=lambda v: 64 if 64 in v else None)),
    R("Raw clinical values with age pass through no encoder trained on labels", "0.004", E,
      csv_(ED2, "estimate", {"row": "2"}), claim="raw minus BRAN embedding"),
    R("Six conditions (elevated A1C, high blood pressure", "six", C,
      enum(["elevated A1C", "high blood pressure", "high cholesterol", "obesity", "prediabetes", "type 2 diabetes"])),
    # Methods, completion
    R("For hemoglobin we also compared the mean estimate with the mean measured value in seven bands", "seven", C, S_KBANDS),
    R("For hemoglobin we also compared the mean estimate with the mean measured value in seven bands", "11", O,
      js(AG06, "hb_calibration_by_true_band/cbc_cohort_with_retina", fn=lambda v: 11 if "below_11" in v else None), occ=1),
    R("For hemoglobin we also compared the mean estimate with the mean measured value in seven bands", "1", O,
      js(AG06, "hb_calibration_by_true_band/cbc_cohort_with_retina",
         fn=lambda v: 1 if all(f"{a}_to_{a + 1}" in v for a in range(11, 16)) else None)),
    R("For hemoglobin we also compared the mean estimate with the mean measured value in seven bands", "11", O,
      js(AG06, "hb_calibration_by_true_band/cbc_cohort_with_retina", fn=lambda v: 11 if "11_to_12" in v else None), occ=2),
    R("For hemoglobin we also compared the mean estimate with the mean measured value in seven bands", "16", O,
      js(AG06, "hb_calibration_by_true_band/cbc_cohort_with_retina", fn=lambda v: 16 if "15_to_16" in v else None), occ=1),
    R("For hemoglobin we also compared the mean estimate with the mean measured value in seven bands", "16", O,
      js(AG06, "hb_calibration_by_true_band/cbc_cohort_with_retina", fn=lambda v: 16 if "16_and_above" in v else None), occ=2),
    R("in participants with measured values below 12 g/dL, a research cutoff", "12", O, S_HB12),
    R("Native hemoglobin intervals were split-conformal 90% intervals", "90%", H, js(AG09, "result/interval_level", X100)),
    R("Each held-out fold was split into calibration and scoring halves", "half", H,
      code("research/run_bran_v5_cbc_uncertainty.py", r"'calibration_fraction': ([0-9.]+)", note="imported by the quantile Q4 runner"), occ=1),
    R("Each held-out fold was split into calibration and scoring halves", "half", H,
      code("research/run_bran_v5_cbc_uncertainty.py", r"'calibration_fraction': ([0-9.]+)", note="imported by the quantile Q4 runner"), occ=2),
    R("Each held-out fold was split into calibration and scoring halves", "20", H,
      code("research/run_bran_v5_cbc_uncertainty.py", r"'minimum_calibration': (\d+)", note="imported by the quantile Q4 runner")),
    R("with variants that also received 64 principal components of the retinal features", "64", H,
      design("ridge comparator arm ridge_noncbc_pca64_age", 64, path=AG06, key="comparator_diagnostics/pca64_explained_variance_by_fold")),
    R("We also scored the five-fold ensemble and the single deployed checkpoint", "five", C, S_FOLDS),
    R("The single deployed model was the fold-0 model", "fold-0", O,
      js(AG10, "results/S2_hb_from_eye", fn=lambda v: 0 if "fold0_sensitivity" in v else None, note="key name fold0_sensitivity")),
    R("a logistic model fitted on the other four folds converted estimated hemoglobin", "four", C,
      ifjs(A3, "parameters/folds", fn=lambda v: v - 1)),
    R("a logistic model fitted on the other four folds converted estimated hemoglobin", "12", O, S_HB12),
    R("Net benefit was computed at thresholds from 0.05 to 0.50", "0.05", H,
      js(AG08, "cutoffs/below_12/contrasts/eye_plus_remaining_minus_remaining_no_eye/probability_models/logistic_recalibration/delta_net_benefit",
         fn=lambda v: min(D(k) for k in v))),
    R("Net benefit was computed at thresholds from 0.05 to 0.50", "0.50", H,
      js(AG08, "cutoffs/below_12/contrasts/eye_plus_remaining_minus_remaining_no_eye/probability_models/logistic_recalibration/delta_net_benefit",
         fn=lambda v: max(D(k) for k in v))),
    R("Net benefit was computed at thresholds from 0.05 to 0.50", "0.10", H, js(AG08, "cutoffs/below_12/prespecified_claims/threshold")),
    R("On the official test, net benefit was assessed for the fold-0 model", "fold-0", O,
      js(AG10, "results/S3_low_hb_net_benefit", fn=lambda v: 0 if "fold0_deployed_estimand" in v else None, note="key name fold0_deployed_estimand")),
    R("On the official test, net benefit was assessed for the fold-0 model", "five", C, S_FOLDS),
    R("an L2-penalized logistic classifier for each of 25 conditions", "25", C, js(AG07, "report/screening_endpoints", fn=len)),
    R("Extended Data Fig. 3f reports the AUROC of estimated hemoglobin", "12", O, S_HB12),
    R("To test detection with incomplete inputs, we scored the native heads", "25%", H, S_RATE["25%"]),
    R("To test detection with incomplete inputs, we scored the native heads", "50%", H, S_RATE["50%"]),
    R("To test detection with incomplete inputs, we scored the native heads", "75%", H, S_RATE["75%"]),
    R("Four comparators were fitted on each outer training fold", "four", C, S_COMP4),
    R("Histogram gradient boosting handled missing values natively", "64", H,
      code("analysis/missingness_baselines/BRAN_OVERNIGHT_2026-10-01/missingness_baselines/mb_kernel.py", r"PCA_COMPONENTS = (\d+)")),
    R("Multiple imputation by chained equations produced five imputations", "five", H,
      code("analysis/missingness_baselines/BRAN_OVERNIGHT_2026-10-01/missingness_baselines/mb_kernel.py", r"'imputations': (\d+)")),
    R(("The primary contrast was BRAN minus gradient boosting in macro AUROC averaged over the five", "primary contrast was BRAN minus gradient boosting in macro AUROC averaged over the five"), "five", C, S_PAT5),
    R("Fewer than 20 participants abstained under any pattern", "20", C,
      comp("aggregate", AG05, "coverage/<pattern>/abstained_floor20 equals fewer_than_20 for every pattern",
           _abstain_all_fewer_than_20)),
    # Methods, clinical characterization
    R("We described how the conditions relate to one another in the state under three", "three", C, js(AG12, "routes", fn=len)),
    R("Using the fold-0 encoder in previously exposed AI-READI", "fold-0", O, S_FOLD0_NET),
    R("Using the fold-0 encoder in previously exposed AI-READI", "26", C, js(AG12, "endpoint_names", fn=len)),
    R("the similarity of two conditions is the cosine", "two", C, design("a pair of conditions", 2)),
    R("A profile required at least 100 people", "100", H, js(AG13, "declarations/upstream_minimum_population")),
    R("A profile required at least 100 people", "20", H, js(AG13, "declarations/upstream_minimum_cases_and_noncases"), occ=1),
    R("A profile required at least 100 people", "20", H, js(AG13, "declarations/upstream_minimum_cases_and_noncases"), occ=2),
    R("A profile required at least 100 people", "25", C, S_AG12_25),
    R("In each setting we linked every profile to its three most similar", "three", H,
      js(AG12, "declarations/edge_rule", fn=lambda s: Decimal(3) if "top3" in s else None)),
    R("Simultaneous 95% bands across all 300 evaluable pairs", "300", C, S_300),
    R("Simultaneous 95% bands across all 300 evaluable pairs", "1,000", H, S_BOOT_AG13),
    R("Simultaneous 95% bands across all 300 evaluable pairs", "0.05", H,
      js(AG13, "declarations/direction_rule", fn=lambda s: D(re.search(r"at_most_([0-9.]+)", s).group(1)))),
    R("We also tested eight pairs chosen after the networks were seen", "eight", C,
      enum(["high blood pressure with glaucoma", "prediabetes with glaucoma", "cataracts with falls",
            "hearing impairment with elevated A1C", "hearing impairment with high cholesterol", "heart attack with stroke",
            "heart attack with other neurological conditions", "stroke with mild cognitive impairment"])),
    R("We also tested eight pairs chosen after the networks were seen", "300", C, S_300),
    R("we grouped states from the fold-4 encoder computed from the 33", "fold-4", O, S_FOLD4_OBES),
    R("we grouped states from the fold-4 encoder computed from the 33", "33", C, S_33),
    R("Groups were defined with UMAP followed by K-means with three clusters", "three", H,
      code("analysis/obesity_groups/bran_r7_obesity_modality_v1.py", r"\nK = (\d+)\n")),
    R("Groups were defined with UMAP followed by K-means with three clusters", "0", O,
      code("analysis/obesity_groups/bran_r7_obesity_fixed_target_v2.py", r'"discovery": np\.isin\(folds, \((\d), (\d), (\d)\)\)', group=1)),
    R("Groups were defined with UMAP followed by K-means with three clusters", "2", O,
      code("analysis/obesity_groups/bran_r7_obesity_fixed_target_v2.py", r'"discovery": np\.isin\(folds, \((\d), (\d), (\d)\)\)', group=3)),
    R("Groups were defined with UMAP followed by K-means with three clusters", "fold 3", O,
      code("analysis/obesity_groups/bran_r7_obesity_fixed_target_v2.py", r'"characterization": folds == (\d)')),
    R("Groups were defined with UMAP followed by K-means with three clusters", "fold 4", O,
      code("analysis/obesity_groups/bran_r7_obesity_modality_v1.py", r"evaluation = prepared\._folds == (\d)")),
    R("The prespecified stability requirement was a median adjusted Rand index of at least 0.75", "0.75", H,
      code("analysis/obesity_groups/bran_r7_obesity_modality_v1.py", r"MIN_STABILITY_MEDIAN = ([0-9.]+)")),
    R("Performance was log loss in bits per person in fold 4", "fold 4", O,
      code("analysis/obesity_groups/bran_r7_obesity_modality_v1.py", r"evaluation = prepared\._folds == (\d)")),
    R("we learned a profile from clinical-only states of the fold-4 encoder", "fold-4", O, S_FOLD4_LIVER),
    R("Eligible participants were aged 20 to 79", "20", H, code(LIVER_SRC, r"age_ok = math\.isfinite\(age_years\[i\]\) and ([0-9.]+) <= age_years\[i\] <= ([0-9.]+)")),
    R("Eligible participants were aged 20 to 79", "79", H, code(LIVER_SRC, r"age_ok = math\.isfinite\(age_years\[i\]\) and ([0-9.]+) <= age_years\[i\] <= ([0-9.]+)", group=2)),
    R("Eligible participants were aged 20 to 79", "two", H, code(LIVER_SRC, r"enough_cbc = int\(observed21\[i, :9\]\.sum\(\)\) >= (\d+)")),
    R("Eligible participants were aged 20 to 79", "ten", H, code(LIVER_SRC, r"and count >= (\d+)")),
    R("Eligible participants were aged 20 to 79", "30%", H, code(LIVER_SRC, r"siqr_value / stiffness_value < ([0-9.]+)", conv=lambda s: D(s) * 100)),
    R("A raw-measurement profile was built the same way from the 43 clinical", "43", C, S_43CODE),
    R("A spot urine albumin-to-creatinine ratio of at least 30 mg/g", "30", H, code(LIVER_SRC, r"ratio >= ([0-9.]+) else")),
    R("formed a four-test family", "four", H, S_FAM4),
    R("A post hoc analysis added platelet count, albumin and bilirubin", "4,416", C, tsv(AG18, {"slot": "bran_extended"}, "n")),
    R("The healthy reference was KNHANES 2022 adults aged 40 to 79", "40", H,
      code("analysis/death_replication/BRAN_OVERNIGHT_2026-10-01/knhanes_modalities/knm_protocol.py", r"'age_exact_years': \((\d+), (\d+)\)")),
    R("The healthy reference was KNHANES 2022 adults aged 40 to 79", "79", H,
      code("analysis/death_replication/BRAN_OVERNIGHT_2026-10-01/knhanes_modalities/knm_protocol.py", r"'age_exact_years': \((\d+), (\d+)\)", group=2)),
    R("The healthy reference was KNHANES 2022 adults aged 40 to 79", "18.5", H,
      code("analysis/death_replication/BRAN_OVERNIGHT_2026-10-01/knhanes_modalities/knm_protocol.py", r"'bmi_range': \(([0-9.]+), ([0-9.]+)\)")),
    R("The healthy reference was KNHANES 2022 adults aged 40 to 79", "30", H,
      code("analysis/death_replication/BRAN_OVERNIGHT_2026-10-01/knhanes_modalities/knm_protocol.py", r"'bmi_range': \(([0-9.]+), ([0-9.]+)\)", group=2)),
    R("The healthy reference was KNHANES 2022 adults aged 40 to 79", "1,500", C,
      js(AG20, "result/knhanes_transform/recomputed/healthy_reference_floor20", note="released lower bound, floored to 20")),
    R("The state, from the fold-0 encoder, used age and 13 laboratory", "fold-0", O,
      js(AG19P, "parameters/d2r_attempt3/model/frame", fn=lambda s: 0 if s.startswith("fold 0") else None,
         stype="aggregate", note="mortality run protocol, model frame 'fold 0 deployed frame'")),
    R("The state, from the fold-0 encoder, used age and 13 laboratory", "13", C,
      code("analysis/death_replication/BRAN_OVERNIGHT_2026-10-01/knhanes_modalities/knm_protocol.py",
           r"'physiology': 'at_least_one_of_(thirteen)_labs", conv=lambda s: Decimal(13) if s == "thirteen" else None,
           note="the printed list (8 CBC values without RDW, ALT, AST, urea nitrogen, creatinine, fasting glucose) also counts 13")),
    R("computed on the ten principal components that explained 99%", "ten", C, js(AG20, "result/knhanes_transform/recomputed/pca_components")),
    R("computed on the ten principal components that explained 99%", "99%", H,
      code("analysis/death_replication/BRAN_OVERNIGHT_2026-10-01/knhanes_modalities/knm_protocol.py", r"'pca_variance_target': ([0-9.]+)",
           conv=lambda s: D(s) * 100, note="AG20 recomputed variance explained 0.9926")),
    R("We evaluated it in NHANES 1999 to 2004 participants aged 40 to 79", "40", H,
      textrx(AG19P, r"exact age (\d+) to (\d+)", group=1)),
    R("We evaluated it in NHANES 1999 to 2004 participants aged 40 to 79", "79", H,
      textrx(AG19P, r"exact age (\d+) to (\d+)", group=2)),
    R(("These three cycles were not used to train the encoder", "so these three cycles were not used to train it"), "three", C, js(AG19, "result/cohort/cycles", fn=len)),
    R("An extended model added an indicator for any missing value and 19", "19", C, S_LAB19),
    R("discovery cycles (at least 15,900 people analyzed)", "15,900", C,
      js(AG20, "result/outcomes/part_d/analytic_participants_floor20", note="released lower bound, floored to 20")),
    R("two-member Holm family", "two", C, js(AG20, "result/outcomes/part_d/holm_adjusted_p", fn=len)),
    # Methods, external validation
    R("In KNHANES, the fold-0 encoder received age and 17 clinical inputs", "fold-0", O,
      js(AG21P, "receipts/model/checkpoint/fold", note="KNHANES run protocol; parameters/model/frame is R7_attempt1_fold0")),
    R("In KNHANES, the fold-0 encoder received age and 17 clinical inputs", "17", C, S_K17),
    R(("Readouts were fitted in 10,620 adults", "Readouts were fitted in at least 10,620 adults"), "10,620", C, S_K10620),
    R(("Readouts were fitted in 10,620 adults", "Readouts were fitted in at least 10,620 adults"), "5,600", C, S_K5600),
    R(("Readouts were fitted in 10,620 adults", "Readouts were fitted in at least 10,620 adults"), "19", O, js(AG21, "results/populations/test_2024", fn=lambda v: 19 if "adults_19_to_79" in v else None)),
    R(("Readouts were fitted in 10,620 adults", "Readouts were fitted in at least 10,620 adults"), "79", O, js(AG21, "results/populations/test_2024", fn=lambda v: 79 if "adults_19_to_79" in v else None)),
    R("The seven targets were self-reported diagnoses", "seven", C, S_K7),
    R("averaged over three patterns (the data as recorded, 50%", "three", C,
      js(AG21, "results/screening/macro/all/primary_three_pattern_average/patterns", fn=len)),
    R("averaged over three patterns (the data as recorded, 50%", "50%", H, design("KNHANES pattern drop50", 50, path=AG21, key="pattern drop50")),
    R("with a margin of −0.010", "-0.010", H, S_KMARGIN),
    R("Key secondary analyses tested label efficiency with 250", "250", H,
      table_row(IF6, "e", {"block": "key secondary, label efficiency"}, "pattern_label",
                note="IF6 panel e pattern label '250 labels'") if False else
      js(AG21, "results/label_efficiency/sizes", fn=lambda v: 250 if "250" in v else None,
         note="IF6 panel e names the key secondary at 250 labels")),
    R("The INSPIRE protocol specified the first eligible operation", "60%", H,
      code("research/bran_inspire_source_contract_v1.py", r"return 0 if value < total\*(\d)//(\d)", conv=lambda s: s,
           group=0) if False else
      codefn("research/bran_inspire_source_contract_v1.py", "role_for_person thresholds 3/5 and 4/5",
             lambda t: Decimal(60) if "total*3//5" in t and "total*4//5" in t else None)),
    R("The INSPIRE protocol specified the first eligible operation", "20%", H,
      codefn("research/bran_inspire_source_contract_v1.py", "role_for_person thresholds 3/5 and 4/5",
             lambda t: Decimal(20) if "total*3//5" in t and "total*4//5" in t else None), occ=1),
    R("The INSPIRE protocol specified the first eligible operation", "20%", H,
      codefn("research/bran_inspire_source_contract_v1.py", "role_for_person thresholds 3/5 and 4/5",
             lambda t: Decimal(20) if "total*3//5" in t and "total*4//5" in t else None), occ=2),
    R("Using the fold-0 state, we fitted three logistic readouts", "fold-0", O,
      js(AG22, "model", fn=lambda s: 0 if s.endswith("fold0") else None, note="INSPIRE report model R7_attempt1_fold0")),
    R("Using the fold-0 state, we fitted three logistic readouts", "three", C, js(AG22, "historical_report/arms", fn=len)),
    R("Using the fold-0 state, we fitted three logistic readouts", "four", C, js(AG22, "historical_report/policy/context_input_width")),
    R("Using the fold-0 state, we fitted three logistic readouts", "18", C, js(AG22, "historical_report/policy/lab_width")),
    R("The test set contained at least 17,660 survivors and 80 deaths", "17,660", C,
      js(AG22, "historical_report/support/nonevent_event_lower_bounds/2/0", note="released lower bound")),
    R("The test set contained at least 17,660 survivors and 80 deaths", "80", C,
      js(AG22, "historical_report/support/nonevent_event_lower_bounds/2/1", note="released lower bound")),
    R("the earliest eligible hemoglobin within 24 hours of admission", "24", H,
      code("research/bran_hirid_v5_observation_kernel.py", r"0\.0 <= time <= ([0-9.]+) and value")),
    R("within the six hours before the target", "six", H,
      code("research/bran_hirid_v5_observation_kernel.py", r"anchor - time <= ([0-9.]+)\)")),
    R("within the six hours before the target", "seven", C, S_HIRID7),
    R("The two studies used different admissions", "two", C, enum(["direct use (H5)", "local fit (H6)"])),
    # Methods, statistics
    R("Unless stated otherwise, intervals are 95% percentile intervals from 1,000", "1,000", H, S_BOOT_A3),
    R("Completion, KNHANES and condition-pair intervals required at least 900", "900", H,
      js(AG06, "bootstrap/minimum_valid", note="KNHANES protocol parameters/bootstrap/minimum_valid and AG13 "
         "declarations/minimum_valid_draws are also 900")),
    R("The liver analysis used a four-test Holm family", "four", H, S_FAM4, occ=1),
    R("The liver analysis used a four-test Holm family", "98.75%", H, S_9875),
    R("The liver analysis used a four-test Holm family", "four", H, S_FAM4, occ=2),
] + [
    R("The foundation-model comparison and mortality analyses used Python", v, O,
      textrx(path, rf'"{key}": "([0-9.]+)"', conv=str, stype="aggregate",
             note="run protocol" + ("; the mortality run protocol records the same" if path == AG03P else "")))
    for v, key, path in (("3.12.4", "python", AG03P), ("2.12.1", "torch", AG03P), ("2.5.0", "numpy", AG03P),
                         ("1.18.0", "scipy", AG03P), ("1.8.0", "sklearn", AG03P), ("1.0.27", "timm", FMP),
                         ("2.21.0", "tensorflow", FMP))
] + [
    # Back matter
    R("Seoul National University Hospital review board", "H-2210-078-1368", O,
      ext("approval number of the INSPIRE dataset record; not checked against a local record")),
    R("Seoul National University Hospital review board", "33842220.7.0000.5505", O,
      ext("CAAE number of the BRSET dataset record; not checked against a local record")),
    R("We analyzed AI-READI version 3.0.0", "3.0.0", O, ext("AI-READI release; no local code path names this version")),
    R("We analyzed AI-READI version 3.0.0", "1.4", O, ext("MIMIC-III release; no local code path names this version")),
    R("We analyzed AI-READI version 3.0.0", "3.1", O, code("research/bran_clinical_dictionary_binding_v1.py", r"mimiciv-(3\.1)", conv=str)),
    R("We analyzed AI-READI version 3.0.0", "2.0", O, code("research/run_bran_eicu_discovery_admission_e1.py", r"eicu-crd-(2\.0)", conv=str)),
    R("We analyzed AI-READI version 3.0.0", "1.1.1", O, code("research/bran_hirid_source_h3.py", r"hirid-(1\.1\.1)", conv=str)),
    R("We analyzed AI-READI version 3.0.0", "1.4.2", O, ext("INSPIRE release; no local code path names this version")),
    R("We analyzed AI-READI version 3.0.0", "1.0.1", O, code("research/run_bran_retinal_group_readiness_v1.py", r"brazilian-ophthalmological-(1\.0\.1)", conv=str)),
    R("We analyzed AI-READI version 3.0.0", "0.1.0", O, code("research/bran_clinical_dictionary_binding_v1.py", r"nwicu-northwestern-icu-(0\.1\.0)", conv=str)),
    R("the scripts that rebuild and check all ten figures", "ten", C, enum([f"Fig. {i}" for i in range(1, 7)] + [f"Extended Data Fig. {i}" for i in range(1, 5)])),
    # Extended Data Fig. 1 legend
    R("The slate horizontal line marks the BRAN embedding (0.695)", "0.695", E, csv_(ED1R, "auroc", {"model": "BRAN embedding"}), claim="BRAN embedding macro"),
    R("Bars start at 0.50 (chance)", "0.50", O, design("AUROC of a random ranking", 0.5)),
    R("Combined models reduced to 64 principal components (not drawn)", "64", H, js(AG03, "layout/pca_dims", fn=lambda v: 64 if 64 in v else None)),
    R("Combined models reduced to 64 principal components (not drawn)", "0.696", E,
      comp("aggregate", "BRAN_FIGURES_FINAL_2026-12-12/aggregates/" + CORE, f"{MACRO} min auroc over the three pca64 combined arms",
           _core(MACRO, lambda d: min(D(d[a]["auroc"]) for a in PCA_ARMS)))),
    R("Combined models reduced to 64 principal components (not drawn)", "0.697", E,
      comp("aggregate", "BRAN_FIGURES_FINAL_2026-12-12/aggregates/" + CORE, f"{MACRO} max auroc over the three pca64 combined arms",
           _core(MACRO, lambda d: max(D(d[a]["auroc"]) for a in PCA_ARMS)))),
    R("With multilayer perceptron readouts (not drawn), all four combined models", "four", C,
      enum(["RETFound-Green", "DINOv3", "VisionFM", "Labrador"], note="four mlp combined arms in core_claims")),
    R("With multilayer perceptron readouts (not drawn), all four combined models", "0.024", E,
      comp("aggregate", "BRAN_FIGURES_FINAL_2026-12-12/aggregates/" + CORE, f"{PAIRED} min delta over the four mlp combined arms",
           _core(PAIRED, lambda d: min(D(d[a]["delta"]) for a in MLP_ARMS)))),
    R("With multilayer perceptron readouts (not drawn), all four combined models", "0.063", E,
      comp("aggregate", "BRAN_FIGURES_FINAL_2026-12-12/aggregates/" + CORE, f"{PAIRED} max delta over the four mlp combined arms",
           _core(PAIRED, lambda d: max(D(d[a]["delta"]) for a in MLP_ARMS)))),
    R("With multilayer perceptron readouts (not drawn), all four combined models", "0.002", E, ifjs(CORE, f"{PAIRED}/mlp_bran_combined_state/delta")),
    R("With multilayer perceptron readouts (not drawn), all four combined models", "-0.002", IB, ifjs(CORE, f"{PAIRED}/mlp_bran_combined_state/ci95/0")),
    R("With multilayer perceptron readouts (not drawn), all four combined models", "0.006", IB, ifjs(CORE, f"{PAIRED}/mlp_bran_combined_state/ci95/1")),
    R("Raw clinical values with age reached 0.691", "0.691", E, ifjs(CORE, f"{MACRO}/raw_clinical_age/auroc")),
    R("Raw clinical values with age reached 0.691", "0.682", IB, ifjs(CORE, f"{MACRO}/raw_clinical_age/ci95/0")),
    R("Raw clinical values with age reached 0.691", "0.701", IB, ifjs(CORE, f"{MACRO}/raw_clinical_age/ci95/1")),
    R("Raw clinical values with age reached 0.691", "-0.001", E, ifjs(CORE, f"{PAIRED}/bran_clinical_state/delta")),
    R("Raw clinical values with age reached 0.691", "-0.008", IB, ifjs(CORE, f"{PAIRED}/bran_clinical_state/ci95/0")),
    R("Raw clinical values with age reached 0.691", "0.007", IB, ifjs(CORE, f"{PAIRED}/bran_clinical_state/ci95/1")),
    R("scored above BRAN's retinal-only embedding (0.623)", "0.623", E, ifjs(CORE, f"{MACRO}/bran_retinal_state/auroc")),
    R("Whiskers, marginal 95% intervals from 1,000 participant bootstrap draws", "1,000", H, S_BOOT_AG03),
    R("b, Paired difference in macro AUROC over 26 conditions for BRAN's native heads", "26", C, S_26),
    # Extended Data Fig. 2 legend
    R("VisionFM last-four-layer features reduced to 64", "four", H, design("VisionFM last four layers, arm visionfm_last4", 4, path=AG03, key="arm visionfm_last4")),
    R("VisionFM last-four-layer features reduced to 64", "64", H, js(AG03, "layout/pca_dims", fn=lambda v: 64 if 64 in v else None)),
    R("VisionFM last-four-layer features reduced to 64", "two", C, enum(["VisionFM PCA-64 logistic combined", "DINOv3 perceptron combined"])),
    R("Missing-field rows use the native heads averaged over five removal patterns", "five", C, S_PAT5),
    # Extended Data Fig. 3 legend
    R("c, Hemoglobin MAE below 12 g/dL with paired differences", "12", O, S_HB12),
    R("d, Macro AUROC over 25 conditions for one classifier", "25", C, js(AG07, "report/screening_endpoints", fn=len)),
    R("e, BRAN minus ridge models given the same inputs plus 64", "64", H,
      design("ridge comparator with 64 retinal components", 64, path=SD.name + "/cbc_ed_e_bran_minus_ridge_retinal.csv", key="series labels")),
    R("f, AUROC for hemoglobin below 12 g/dL", "12", O, S_HB12),
    R("g, Four arms of d", "four", C,
      csv_("cbc_ed_g_downstream_four_arms.csv", "estimate", {"subplot": "macro_auroc"}, agg=lambda rows: Decimal(len(rows)))),
    R("Black error bars (d, f and g) and horizontal lines, 95% intervals from 1,000", "1,000", H, S_BOOT_AG06),
    R("The AUROC bars in d, f and g show the same three settings", "three", C, enum(["with the retina", "without the retina", "retina and age only"])),
    R("AUROC bars start at 0.5 (chance)", "0.5", O, design("AUROC of a random ranking", 0.5)),
    R("Dashed lines in h, a calibration slope of 1", "1", O, design("ideal calibration slope", 1)),
    R("At least 1,880 development participants, five-fold cross-validated", "1,880", C,
      csv_("cbc_ed_a_mae_relative_to_median.csv", "n_at_least", agg=lambda rows: min(D(r["n_at_least"]) for r in rows))),
    R("At least 1,880 development participants, five-fold cross-validated", "five", C, S_FOLDS),
    R("At least 1,880 development participants, five-fold cross-validated", "160", C,
      csv_("cbc_ed_c_low_hemoglobin.csv", "n_at_least", agg=lambda rows: min(D(r["n_at_least"]) for r in rows))),
    R("At least 1,880 development participants, five-fold cross-validated", "12", O, S_HB12),
    R(("Ridge was more accurate than BRAN for six of nine values", "for six of nine values with the retina and age alone"), "six", C,
      csv_("cbc_ed_e_bran_minus_ridge_retinal.csv", "ci_low", {"series_key": "retina_and_age_only"},
           agg=lambda rows: Decimal(sum(1 for r in rows if D(r["ci_low"]) > 0)),
           note="count of values whose paired interval for BRAN minus ridge lies above zero. Point estimates favor ridge for 8 of 9")),
    R(("Ridge was more accurate than BRAN for six of nine values", "for six of nine values with the retina and age alone"), "nine", C, S_9),
    R(("Ridge was more accurate than BRAN for six of nine values", "for six of nine values with the retina and age alone"), "12", O, S_HB12),
    # Extended Data Fig. 4 legend
    R("BRAN without retinal input in three external cohorts", "three", C, S_EXT3),
    R("b, KNHANES primary endpoint, macro AUROC for seven", "seven", C, S_K7),
    R("b, KNHANES primary endpoint, macro AUROC for seven", "5,600", C, S_K5600),
    R("b, KNHANES primary endpoint, macro AUROC for seven", "50%", H, design("KNHANES pattern drop50", 50, path=AG21, key="pattern drop50")),
    R("The prespecified noninferiority margin for BRAN minus gradient boosting", "-0.010", H, S_KMARGIN),
    R("Holm-adjusted one-sided P = 0.400 and 0.084", "0.400", PV,
      table_row(IF6, "e", {"block": "key secondary, label efficiency"}, "holm_adjusted_p_one_sided")),
    R("Holm-adjusted one-sided P = 0.400 and 0.084", "0.084", PV,
      table_row(IF6, "e", {"block": "key secondary, haemoglobin error g/dL"}, "holm_adjusted_p_one_sided")),
    R("With 500 fitting labels, BRAN trailed logistic regression", "500", H,
      js(AG21, "results/label_efficiency/sizes", fn=lambda v: 500 if "500" in v else None)),
] + [
    R("With 500 fitting labels, BRAN trailed logistic regression", v, k,
      js(AG21, "results/label_efficiency/sizes/500/contrasts/bran_state_logistic_minus_raw_logistic/" + key), occ=1)
    for v, k, key in (("-0.004", E, "point"), ("-0.007", IB, "ci95/0"), ("-0.001", IB, "ci95/1"))
] + [
    R("Bias of the native hemoglobin head differed by sex", v, k,
      js(AG21, f"results/hemoglobin/patterns/natural/{sex}/arms/r7_native/bias/{key}"))
    for sex, trip in (("men", ("-0.885", "-0.934", "-0.837")), ("women", ("0.707", "0.662", "0.752")))
    for v, k, key in zip(trip, (E, IB, IB), ("estimate", "ci95/0", "ci95/1"))
] + [
    R("had a bias of +2.31 g/dL and 40.6% coverage", "8,960", C,
      uns("No aggregate holds a HiRID admission count. IF6 panel a and panel g mark it withheld or PLACEHOLDER, "
          "H6 and H7 mark denominator counts suppressed, and paper/extract/check_external.py asserts that no saved "
          "file holds 8,960")),
    R("had a bias of +2.31 g/dL and 40.6% coverage", "2.31", E,
      csv_(EXD, "bias_g_dl", {"label": "BRAN", "group": "Direct use"},
           verify=js(AG23, "rows/2/estimate", note="H5 report row native_signed_bias, R7, overall"))),
    R("had a bias of +2.31 g/dL and 40.6% coverage", "40.6%", P, js(AG25, "report/overall/metrics/native/coverage/estimate", X100)),
    R("had a bias of +2.31 g/dL and 40.6% coverage", "90%", H,
      code("research/bran_hirid_adaptation_h4.py", r'"nominal_interval_level": ([0-9.]+)', conv=lambda s: D(s) * 100,
           note="H7 applies the AI-READI calibrated 90% radius, IF6 panel g notes")),
    R("had a bias of +2.31 g/dL and 40.6% coverage", "39.5", IB, js(AG25, "report/overall/metrics/native/coverage/ci95/0", X100)),
    R("had a bias of +2.31 g/dL and 40.6% coverage", "41.6%", IB, js(AG25, "report/overall/metrics/native/coverage/ci95/1", X100)),
    R("A separate study fitted ridge readouts locally on admissions", "60%", H,
      codefn("research/run_bran_hirid_h4.py", "role_for_identifier buckets 0 to 5 of 10",
             lambda t: Decimal(60) if "0 if bucket < 6 else (1 if bucket < 8 else 2)" in t else None,
             note="H6 imports run_bran_hirid_h4 for the role assignment")),
    R("A separate study fitted ridge readouts locally on admissions", "20%", H,
      codefn("research/run_bran_hirid_h4.py", "role_for_identifier buckets 6 to 7 of 10",
             lambda t: Decimal(20) if "0 if bucket < 6 else (1 if bucket < 8 else 2)" in t else None), occ=1),
    R("A separate study fitted ridge readouts locally on admissions", "20%", H,
      codefn("research/run_bran_hirid_h4.py", "role_for_identifier buckets 8 to 9 of 10",
             lambda t: Decimal(20) if "0 if bucket < 6 else (1 if bucket < 8 else 2)" in t else None), occ=2),
    R("The two studies use different admissions", "two", C, enum(["direct use (H5)", "local fit (H6)"])),
    R("Numbers in the bars are the estimates, rounded to three decimals", "three", O, design("rounding rule of the figure labels", 3)),
    R("Whiskers, 95% intervals from 1,000 bootstrap draws, of primary sampling units", "1,000", H, S_BOOT_K),
    R("which in c are adjusted for the two comparisons", "two", C, js(AG22, "historical_report/policy/multiplicity_comparisons")),
    R("AUROC bars start at 0.5, which is chance", "0.5", O, design("AUROC of a random ranking", 0.5)),
]


# 7b. Rules for numbers that V3.3 prints and V3.2 did not.
#     They never match in V3.2.

def _ridge_similar_or_lower():
    b = {r["value_key"]: r for r in _rows(SD / "cbc_ed_b_bran_without_retina_minus_ridge.csv")}
    e = {(r["value_key"], r["series_key"]): r for r in _rows(SD / "cbc_ed_e_bran_minus_ridge_retinal.csv")}
    better = {v for v in b if D(b[v]["ci_high"]) < 0} | {v for v in b if D(e[(v, "panel_hidden_with_retina")]["ci_high"]) < 0}
    return Decimal(len(b) - len(better))


def _routes(fn):
    def get(text):
        routes = re.findall(r"'(\w+)'", re.search(r"'screening_routes': \[([^\]]*)\]", text).group(1))
        return Decimal(fn(routes))
    return get


def _site_decimals():
    d = _json(ROOT / AG04S)
    vals = [x for k in ("mhoccur_ear", "mhoccur_oa", "mhterm_dm2") for x in
            [d[k]["age_site"]["difference"]] + list(d[k]["age_site"]["difference_ci95"])]
    return Decimal(max(len(repr(v).split(".")[1]) for v in vals))


PROTO2 = "research/bran_multisource_protocol_v2.py"
MBK = "analysis/missingness_baselines/BRAN_OVERNIGHT_2026-10-01/missingness_baselines/mb_kernel.py"
MBE = "analysis/missingness_baselines/BRAN_OVERNIGHT_2026-10-01/missingness_baselines/mb_evaluate.py"
JOINT_RAW = "result/outcomes/part_h/endpoints/all_cause/models/bran_and_raw_comparator_base/raw_reference_distance_per_sd"
DISC = "result/outcomes/part_d/exposures/bran_reference_distance/endpoints/all_cause/models"

RULES += [
    # Abstract
    R("its embedding readout (0.695)", "0.695", E, csv_(F3A, "auroc", {"model": "BRAN embedding"}), claim="BRAN embedding macro"),
    # Fig. 1 legend
    R("each source contributed to fold 0 in the final training stage", "fold 0", O,
      csv_("fig1a_training_sources.csv", "stage",
           agg=lambda rows: Decimal(0) if {r["stage"] for r in rows} == {"R7_continuation_fold0"} else None,
           note="every Fig. 1a count is from stage R7_continuation_fold0 of AG01")),
    # Results, age check, two bounds printed at the stored precision
    R("Adding the score to logistic models containing age and age squared", "0.1725", IB, js(AG04["dm2"], "difference_ci95/1",
      note="stored at four decimals and printed as stored, because the last digit is 5")),
    R("Adding the score to logistic models containing age and age squared", "0.0015", IB, js(AG04["oa"], "difference_ci95/0",
      note="stored at four decimals and printed as stored, because the last digit is 5")),
    # Fig. 2 legend
    R("with whiskers showing marginal paired 95% intervals from 1,000", "1,000", H, S_BOOT_AG03),
    R("One-sided tests of the family means were Holm-adjusted across 12 tests", "12", C, js(AG03, "results/amendment_1/holm/family_size")),
] + [
    # Results, Fig. 3, retina removed
    R("With the retina removed, no paired interval showed BRAN ahead", v, k,
      csv_(MFP, col, {"pattern_key": "no_retina", "contrast_key": "BRAN_minus_LATE_FUSION"},
           verify=table_row(IF6, "d", {"quantity": "BRAN minus comparator, paired", "arm_or_comparator": "LATE_FUSION",
                                       "pattern": "no_retina"}, col)))
    for v, k, col in (("-0.012", E, "estimate"), ("-0.016", IB, "ci95_low"), ("-0.007", IB, "ci95_high"))
] + [
    # Results, Fig. 4
    R(("Raw clinical values with age pass through no label-trained encoder", "Raw clinical values with age, which pass through no label-trained encoder"), "0.691", E, ifjs(CORE, f"{MACRO}/raw_clinical_age/auroc")),
    R(("Raw clinical values with age pass through no label-trained encoder", "Raw clinical values with age, which pass through no label-trained encoder"), "-0.004", IB, csv_(ED2, "ci_low", {"row": "2"})),
    R(("Raw clinical values with age pass through no label-trained encoder", "Raw clinical values with age, which pass through no label-trained encoder"), "0.012", IB, csv_(ED2, "ci_high", {"row": "2"})),
    R("The model combining all 3,072 VisionFM features", "3,072", C, js(AG03, "layout/rep_widths", fn=lambda v: dict(v)["visionfm_last4"])),
    R("With VisionFM reduced to 64 principal components", "64", H, js(AG03, "layout/pca_dims", fn=lambda v: 64 if 64 in v else None)),
    R("With VisionFM reduced to 64 principal components", "0.697", E, ifjs(CORE, f"{MACRO}/visionfm_last4_pca64_clinical_age/auroc")),
    R("With VisionFM reduced to 64 principal components", "-0.002", E, csv_(ED2, "estimate", {"row": "3"})),
    R("With VisionFM reduced to 64 principal components", "-0.009", IB, csv_(ED2, "ci_low", {"row": "3"})),
    R("With VisionFM reduced to 64 principal components", "0.005", IB, csv_(ED2, "ci_high", {"row": "3"})),
    R("native heads scored 0.713", "340", C, js(AG10, "results/people_floor20", note="released lower bound, floored to 20")),
    R("native heads scored 0.713", "24", C, js(AG10, "results/ensemble/admitted_count")),
    R("native heads scored 0.713", "0.713", E, js(AG10, "results/ensemble/arms/bran_native_heads/macro_auroc",
      note="official test split, five-fold ensemble (primary), aggregate releases four decimals")),
    R("native heads scored 0.713", "0.693", IB, js(AG10, "results/ensemble/arms/bran_native_heads/ci95/0")),
    R("native heads scored 0.713", "0.733", IB, js(AG10, "results/ensemble/arms/bran_native_heads/ci95/1")),
    # Results, Fig. 5
    R("In at least 1,880 AI-READI participants with complete CBC measurements", "1,880", C,
      csv_(CBM, "n_at_least", {"value_key": "hemoglobin", "setting_key": "bran_with_retina"}, note="released lower bound, floored to 20")),
    R("reached similar or lower error than BRAN for seven of nine values", "seven", C,
      comp("source_csv", SD.name + "/cbc_ed_b_bran_without_retina_minus_ridge.csv and cbc_ed_e_bran_minus_ridge_retinal.csv",
           "count of the nine values with no BRAN-minus-ridge interval below zero in b or in e (panel hidden with retina)",
           _ridge_similar_or_lower)),
    R("reached similar or lower error than BRAN for seven of nine values", "nine", C, S_9),
] + [
    R("single deployed model, a sensitivity analysis", v, k, js(AG10, key, note="aggregate releases this contrast at four decimals"))
    for v, k, key in (("-0.0343", E, "results/S2_hb_from_eye/fold0_sensitivity/difference_eye_minus_no_eye"),
                      ("-0.0755", IB, "results/S2_hb_from_eye/fold0_sensitivity/ci95/0"),
                      ("0.0055", IB, "results/S2_hb_from_eye/fold0_sensitivity/ci95/1"))
] + [
    # Results, Fig. 6
    R("the other outcome of the four-test family", "four", H, S_FAM4),
    R("(at least 7,600 people and 2,640 deaths)", "7,600", C, js(AG19, "result/outcomes/part_h/analytic_participants_floor20",
      note="released lower bound, floored to 20")),
    R("(at least 7,600 people and 2,640 deaths)", "2,640", C, js(AG19, "result/outcomes/part_h/all_cause_deaths_floor20",
      note="released lower bound, floored to 20")),
    R("and raw distance did not (HR 1.074", "1.074", E, js(AG19, f"{JOINT_RAW}/ratio", note="aggregate releases hazard ratios at four decimals")),
    R("and raw distance did not (HR 1.074", "0.967", IB, js(AG19, f"{JOINT_RAW}/ci95_low")),
    R("and raw distance did not (HR 1.074", "1.194", IB, js(AG19, f"{JOINT_RAW}/ci95_high")),
    R("In the 2009 to 2018 discovery cycles, however, raw distance had the higher hazard ratio", "1.632", E,
      js(AG20, f"{DISC}/raw_analog_base/raw_reference_distance_per_sd/ratio")),
    R("In the 2009 to 2018 discovery cycles, however, raw distance had the higher hazard ratio", "1.541", E,
      js(AG20, f"{DISC}/base/bran_reference_distance_per_sd/ratio")),
    # Fig. 6 legend
    R("The first pair uses 4,506 participants", "4,506", C, tsv(AG17, {"slot": "bran_stiffness"}, "n")),
    R("The second pair adds platelet count, albumin and bilirubin", "4,416", C, tsv(AG18, {"slot": "bran_extended"}, "n")),
    R("The second pair adds platelet count, albumin and bilirubin", "6.40%", E, tsv(AG18B, {"slot": "bran_base"}, "point_percent_difference")),
    R("The second pair adds platelet count, albumin and bilirubin", "4.40%", E, tsv(AG18B, {"slot": "raw_base"}, "point_percent_difference")),
    # Results, external cohorts
    R("noninferiority criterion against mask-trained gradient boosting (difference 0.009", "-0.010", H, S_KMARGIN),
    R("The prespecified primary comparison with raw blood measurements and context", "0.930", E, S_INS("Blood tests + context")),
    R("The prespecified primary comparison with raw blood measurements and context", "0.013", E, S_INS("vs blood tests + context")),
    R("The prespecified primary comparison with raw blood measurements and context", "-0.002", IB, S_INS("vs blood tests + context", "ci95_low")),
    R("The prespecified primary comparison with raw blood measurements and context", "0.030", IB, S_INS("vs blood tests + context", "ci95_high")),
    R("The difference from context alone (0.869)", "0.869", E, S_INS("Context")),
    R("The difference from context alone (0.869)", "0.073", E, S_INS("vs context")),
    R("The difference from context alone (0.869)", "0.034", IB, S_INS("vs context", "ci95_low")),
    R("The difference from context alone (0.869)", "0.116", IB, S_INS("vs context", "ci95_high")),
    R("and a constant local median gave 1.640", "1.640", E, csv_(EXD, "estimate", {"label": "Local median"})),
    # Discussion
    R("Without retinal images, the frozen representation performed like raw-measurement baselines", "0.731", E, S_KN("BRAN")),
    R("Without retinal images, the frozen representation performed like raw-measurement baselines", "0.942", E, S_INS("BRAN + context")),
    R("Without retinal images, the frozen representation performed like raw-measurement baselines", "2.31", E,
      csv_(EXD, "bias_g_dl", {"label": "BRAN", "group": "Direct use"})),
    R("over a median follow-up of 200 months", "200", O, js(AG19, "result/outcomes/part_h/median_followup_months_rounded",
      note="median follow-up in months, rounded to whole months (dr99_pipeline.py)")),
    R("over a median follow-up of 200 months", "19", C, S_LAB19),
    R("six of the 26 conditions may be defined from measurements", "six", C,
      js(AG03, "results/secondary_excluded_endpoints", fn=len, note="the six input-definable conditions listed in the Methods")),
] + [
    # Methods, training schedule
    R("each observed field with a probability that cycled through 25%", r_, H,
      code("research/bran_multisource_training_v2.py", r"_RATES = \(([0-9.]+), ([0-9.]+), ([0-9.]+)\)", group=g, conv=lambda s: D(s) * 100))
    for g, r_ in ((1, "25%"), (2, "50%"), (3, "75%"))
] + [
    R("Paired AI-READI updates showed both modalities in three of every five updates", "three", H,
      codefn(PROTO2, "number of 'both' entries in PARAMETERS screening_routes", _routes(lambda r: r.count("both")))),
    R("Paired AI-READI updates showed both modalities in three of every five updates", "five", H,
      codefn(PROTO2, "length of PARAMETERS screening_routes", _routes(len)), occ=1),
    R("Paired AI-READI updates showed both modalities in three of every five updates", "two", H,
      codefn(PROTO2, "number of single-modality entries in PARAMETERS screening_routes", _routes(lambda r: len(r) - r.count("both")))),
    R("Paired AI-READI updates showed both modalities in three of every five updates", "five", H,
      code("research/bran_multisource_age_v2.py", r"torch\.floor\(value\[interval\] / ([0-9.]+)\)"), occ=2),
    R("Paired AI-READI updates showed both modalities in three of every five updates", "10%", H,
      code("research/bran_multisource_age_v2.py", r"unknown = reported & \(draw < ([0-9.]+)\)", conv=lambda s: D(s) * 100,
           note="the interval share is draw from 0.10 to 0.20, also 10%")),
] + [
    # Methods, age check with site indicators, printed at the four stored decimals
    R("and the gains from adding the retinal score were", v, k, js(AG04S, f"{e}/age_site/{key}"))
    for v, k, e, key in (("0.0150", E, "mhoccur_ear", "difference"), ("0.0044", IB, "mhoccur_ear", "difference_ci95/0"),
                         ("0.0257", IB, "mhoccur_ear", "difference_ci95/1"), ("0.0100", E, "mhoccur_oa", "difference"),
                         ("0.0001", IB, "mhoccur_oa", "difference_ci95/0"), ("0.0198", IB, "mhoccur_oa", "difference_ci95/1"),
                         ("0.0611", E, "mhterm_dm2", "difference"), ("0.0410", IB, "mhterm_dm2", "difference_ci95/0"),
                         ("0.0830", IB, "mhterm_dm2", "difference_ci95/1"))
] + [
    R("and the gains from adding the retinal score were", "four", O,
      comp("aggregate", AG04S, "largest number of decimals among the stored age_site differences and bounds", _site_decimals)),
    # Methods, missing-field comparators
    R("used fixed settings (200 iterations", "200", H, code(MBK, r"'max_iter': (\d+)")),
    R("used fixed settings (200 iterations", "0.05", H, code(MBK, r"'learning_rate': ([0-9.]+)")),
    R("used fixed settings (200 iterations", "15", H, code(MBK, r"'max_leaf_nodes': (\d+)")),
] + [
    R("Logistic penalties were chosen from 0.01, 0.1, 1 and 10", v, H,
      code(MBE, r"for c in \(([0-9.]+), ([0-9.]+), ([0-9.]+), ([0-9.]+)\)", group=g))
    for g, v in ((1, "0.01"), (2, "0.1"), (3, "1"), (4, "10"))
] + [
    R("ridge readouts used a fixed penalty of 100", "100", H, code("research/bran_hirid_adaptation_h4.py", r"RIDGE_ALPHA = ([0-9.]+)")),
    R("(median 200 months)", "200", O, js(AG19, "result/outcomes/part_h/median_followup_months_rounded")),
    R("Official test-split intervals used 2,000 person-level bootstrap draws", "2,000", H, js(AG10, "results/bootstrap/draws")),
    R("BRAN minus gradient boosting over five missingness patterns", "five", C, S_PAT5),
]

# 7c. Rules for numbers that only V3.4 prints. They are appended after the earlier rules, so
# they never take precedence in V3.2 or V3.3, whose outputs are unchanged.
LPC = "fig5c_liver_paired_change.csv"                 # the post hoc liver family of Fig. 6c
D123A = "BRAN_LIVER_MARKER_D123_ATTEMPT1/aggregate.json"
OBRA = "BRAN_R7_OBESITY_RECOVERY_V2_ATTEMPT1/aggregate.json"
OBRC = "BRAN_R7_OBESITY_RECOVERY_2026-10-22/CONTRACT_V1.txt"
SERIES = Path(_ARGS.series)
D123C = "analysis/liver_stiffness/bran_liver_marker_interpretation_d123.py"
AGE2 = "research/bran_multisource_age_v2.py"


def _series(fn):
    def get():
        return fn(_rows(SERIES))
    return get


def _series_src(key, fn, note=""):
    return Source("aggregate", _rel(SERIES), key, _series(fn),
                  None, "table of run aggregates written by build/apply_v34.py, each aggregate hashed and written before the liver "
                  "aggregate. Outcome classes from the round 2 fact sheet, author confirmation pending (comment 48)" + (". " + note if note else ""))


def _effect_studies(rows):
    ids = [r["study"] for r in rows if r["estimated_association"] == "True"]
    files = [Path(f).name for f in _rel_tree() if Path(f).parent == Path("analysis/liver_stiffness") and f.endswith(".py")]
    return Decimal(sum(1 for s in ids if any(re.search(rf"effect_{s.lower()}(?:_|\.py)", f) for f in files)))


def _age_interval_share(t):
    lo, hi = re.search(r"interval = reported & \(draw >= ([0-9.]+)\) & \(draw < ([0-9.]+)\)", t).groups()
    return (D(hi) - D(lo)) * 100


def _floors():
    vals = [D(_walk(_json(ROOT / p), k)) for p, k in (
        (AG03, "parameters/bootstrap/minimum_valid"),
        ("BRAN_OVERNIGHT_2026-10-01/missingness_baselines/results/attempt1/protocol.json", "parameters/bootstrap/minimum_valid_draws"),
        ("BRAN_OVERNIGHT_2026-10-01/eye_blood_completion/EXECUTE_ATTEMPT1/protocol.json", "parameters/bootstrap/minimum_valid"),
        ("BRAN_R7_OBESITY_MODALITY_V1_ATTEMPT4/protocol.json", "minimum_valid_draws"),
        ("BRAN_R7_OBESITY_RECOVERY_V2_ATTEMPT1/protocol.json", "bootstrap/minimum_joint_valid_draws"),
        (AG21P, "parameters/bootstrap/minimum_valid"),
        ("BRAN_R7_INSPIRE_E1_ATTEMPT1/protocol.json", "parameters/minimum_valid_auroc_draws"))]
    for path, rx in (("research/bran_r7_modality_atlas_a3.py", r'"minimum_valid_draws": (\d+)'),
                     ("analysis/condition_networks/bran_condition_landscape_v1.py", r"\nMIN_VALID = (\d+)"),
                     ("research/bran_hirid_hb_evaluation_h2.py", r"\nMIN_VALID_DRAWS = (\d+)"),
                     ("research/bran_hirid_adaptation_h4.py", r"\nMIN_VALID_DRAWS = (\d+)")):
        hits = re.findall(rx, _read(REL / path))
        if len(hits) != 1:
            raise ValueError(f"{path} {rx} matched {len(hits)} times")
        vals.append(D(hits[0]))
    if len(vals) != 11 or len(set(vals)) != 1:
        raise ValueError(f"minimum valid draws differ {vals}")
    return vals[0]


A_PAIRED = "The paired change in the log-stiffness coefficient was"
RULES += [
    # Fig. 5 legend, primary ensemble on the official test split
    R("adding the retina changed hemoglobin MAE by", v, k, js(AG10, key, note="aggregate releases this contrast at four decimals"))
    for v, k, key in (("-0.0615", E, "results/S2_hb_from_eye/ensemble/difference_eye_minus_no_eye"),
                      ("-0.0979", IB, "results/S2_hb_from_eye/ensemble/ci95/0"),
                      ("-0.0275", IB, "results/S2_hb_from_eye/ensemble/ci95/1"))
] + [
    # Results, obesity recovery, primary and secondary contrasts
    R("did not clearly improve recovery of the group labels from raw clinical values", v, k,
      js(OBRA, f"result/recovery/eye_increment_contrasts/raw/{key}", note="prespecified primary contrast (CONTRACT_V1.txt), "
         "equal to eye_increments.tsv at four decimals"))
    for v, k, key in (("0.1696", E, "mean_logloss_reduction"), ("-0.0529", IB, "ci95/0"), ("0.3912", IB, "ci95/1"))
] + [
    R("or from age, BMI, glucose and HbA1c (secondary, 0.1551", v, k, tsv(AG15, {"contrast": "G"}, col,
      note="secondary contrast, fig5b_recovery.csv gives 0.5791 minus 0.4240 for the same arm"))
    for v, k, col in (("0.1551", E, "mean_logloss_reduction"), ("-0.0279", IB, "ci95_low"), ("0.3297", IB, "ci95_high"))
] + [
    # Results, liver, raw-profile values now in the first sentence, and the paired changes
    R("and the raw-profile association from 4.40%", "4.40%", E,
      csv_(LPC, "estimate_pct", {"slot": "raw_base"}, verify=tsv(AG18B, {"slot": "raw_base"}, "point_percent_difference"))),
] + [
    R("and the raw-profile association from 4.40%", v, k,
      csv_("fig5c_liver.csv", col, {"adjustment": "Liver tests added", "profile": "Raw measurements"},
           verify=tsv(AG18, {"slot": "raw_extended"}, vcol)))
    for v, k, col, vcol in (("1.14%", E, "pct_difference", "estimate_percent_difference"),
                            ("-1.50", IB, "ci_low", "ci_98_75_low_percent_difference"),
                            ("3.84%", IB, "ci_high", "ci_98_75_high_percent_difference"))
] + [
    R(A_PAIRED, v, k, csv_(LPC, col, {"slot": slot}, verify=js(D123A, f"analysis/effects/{slot}/{akey}")))
    for v, k, col, slot, akey in (("-0.027", E, "estimate_log", "bran_change", "log_coefficient_change"),
                                  ("-0.048", IB, "ci_low_log", "bran_change", "ci98_75_low_log_change"),
                                  ("-0.006", IB, "ci_high_log", "bran_change", "ci98_75_high_log_change"),
                                  ("0.0070", PV, "p_holm", "bran_change", "p_holm"),
                                  ("-0.032", E, "estimate_log", "raw_change", "log_coefficient_change"),
                                  ("-0.051", IB, "ci_low_log", "raw_change", "ci98_75_low_log_change"),
                                  ("-0.012", IB, "ci_high_log", "raw_change", "ci98_75_high_log_change"),
                                  ("0.0013", PV, "p_holm", "raw_change", "p_holm"))
] + [
    R(A_PAIRED, "98.75%", H, csv_(LPC, "interval_level", {"slot": "bran_change"}, verify=js(D123A, "analysis/interval_percent"))),
    # Results, mortality, ranges written with "to"
    R("In NHANES 1999 to 2004 participants aged 40 to 79 years", "40", O,
      textrx(AG19P, r"exact age (\d+) to (\d+)", group=1, note="run protocol, population_part_h")),
    R("In NHANES 1999 to 2004 participants aged 40 to 79 years", "79", O,
      textrx(AG19P, r"exact age (\d+) to (\d+)", group=2, note="run protocol, population_part_h")),
    # Methods, training, age coarsening
    R("In every batch, each reported age was made unknown with a probability of", "10%", H,
      code(AGE2, r"unknown = reported & \(draw < ([0-9.]+)\)", conv=lambda s: D(s) * 100), occ=1),
    R("In every batch, each reported age was made unknown with a probability of", "five", H,
      code(AGE2, r"torch\.floor\(value\[interval\] / ([0-9.]+)\)")),
    R("In every batch, each reported age was made unknown with a probability of", "10%", H,
      codefn(AGE2, "interval = reported & (draw >= a) & (draw < b), b minus a", _age_interval_share), occ=2),
    # Methods, obesity recovery, number of secondary contrasts
    R("The contrast for raw clinical values was the prespecified primary and the other two were secondary", "two", C,
      comp("aggregate", OBRC, "count of contrasts named secondary (lines 'X minus X_eye log loss is secondary')",
           lambda: Decimal(len(re.findall(r"\w+ minus \w+_eye log loss is secondary", (ROOT / OBRC).read_text(encoding="utf-8")))))),
    # Methods, liver, post hoc marker family
    R("A post hoc analysis, specified after the liver result was known", "4,416", C, csv_(LPC, "n", {"slot": "bran_change"})),
    R("A post hoc analysis, specified after the liver result was known", "three", C,
      code(D123C, r"\nMARKERS = (\([^)]*\))", conv=lambda s: Decimal(len(s.split(","))),
           note="MARKERS = plt, albumin and bilirubin_total")),
    # Methods, exploratory NHANES series
    R("Before it, we had estimated associations of BRAN-derived profiles with 12 other", "12", C,
      _series_src("distinct outcome where estimated_association=True", lambda rs: Decimal(len({r["outcome"] for r in rs if r["estimated_association"] == "True"})))),
    R("Before it, we had estimated associations of BRAN-derived profiles with 12 other", "23", C,
      _series_src("rows where estimated_association=True", lambda rs: Decimal(sum(1 for r in rs if r["estimated_association"] == "True")))),
    R("Each of the 23 analyses had a written protocol with a multiplicity correction", "23", C,
      _series_src("rows where estimated_association=True", lambda rs: Decimal(sum(1 for r in rs if r["estimated_association"] == "True")))),
    R("further NHANES and KNHANES questions stopped before any estimate", "three", C,
      _series_src("rows whose outcome is 'stopped at source support before any estimate'",
                  lambda rs: Decimal(sum(1 for r in rs if r["outcome"] == "stopped at source support before any estimate"))),
      ),
    R("its four-test Holm correction applies to that analysis only", "four", H, S_FAM4),
    R("of these analyses, on tiredness, grip strength and symbol coding, is in the code release with the liver code", "six", C,
      Source("code_constant", "code release: analysis/liver_stiffness", "series studies with an effect module (effect_dNN) in the folder",
             _series(_effect_studies), None, "studies D50, D80, D87, D89, D99 and D103")),
    # Methods, INSPIRE selection code
    R("The selection code kept the first operation of each person", "6", H,
      code("research/bran_inspire_source_contract_v1.py", r"and asa_text!='(\d)'\)", note="select_operations excludes ASA class 6")),
    # Methods, statistics, bootstrap floor of eleven analyses
    R("Intervals for detection, the foundation-model comparisons", "900", H,
      comp("aggregate", "eleven run records and code constants", "minimum valid draws of the atlas A3, AG03, missing-field, completion, "
           "condition-pair, obesity (two), KNHANES, INSPIRE and HiRID (two) analyses, all equal", _floors)),
    # Extended Data Fig. 4 legend
    R("The Local fit rows thus cover only part of the admissions", "two", C, enum(["Direct use", "Local fit"])),
]

# 7d. Rules for numbers that only V3.5 prints. They are appended after the earlier rules, so
# they never take precedence in V3.2 to V3.4, whose outputs are unchanged. The exploratory-series rules read Source Data
# supp_exploratory_series.csv (written by extract/extract_exploratory_series.py), not the V3.4 build table.
SERF = "supp_exploratory_series.csv"
RECON = "BRAN_LIVER_RECONSTRUCTION_CHECK_2026-12-13/RESULT_reconstruction_check.json"
D121A = "BRAN_LIVER_STIFFNESS_D121_ATTEMPT1/aggregate.json"
XWIN = "EIGHT_HOUR_MULTIPLICITY_SENSITIVITY_2026-10-08_V1/table.json"
ISC = "research/bran_inspire_source_contract_v1.py"
MEN = "results/screening/macro/men/primary_three_pattern_average/contrasts/bran_state_logistic_minus_raw_gbm_masktrained"
DNB = "cutoffs/below_12/contrasts/eye_plus_remaining_minus_remaining_no_eye/probability_models/logistic_recalibration/delta_net_benefit/0.10/"


def _assoc():
    return [r for r in _rows(SD / SERF) if r["kind"] == "association"]


def _ser(keydesc, fn, note=""):
    return comp("source_csv", _rel(SD / SERF), keydesc, lambda: Decimal(fn(_assoc())), note)


def _cw(rows):
    return [r for r in rows if r["cross_window_holm_p_48slot"] != ""]


def _cw_sig(rows):
    return [r for r in _cw(rows) if D(r["primary_p"]) < D("0.05")]


def _runner_in_release(r):
    """True when the recorded runner bytes of a series row (runner_sha256) are a file of the same name under analysis/ or
    research/ of the release at REL_COMMIT. Read with git ls-tree and git cat-file, never from the working tree."""
    name = Path(r["runner_script"]).name
    return any(h == r["runner_sha256"] for f, h in _rel_blob_sha256().items()
               if f.startswith(("analysis/", "research/")) and Path(f).name == name)


def _runners_in_release(rows):
    """Rows whose recorded runner bytes are in the release at REL_COMMIT (see _runner_in_release)."""
    return sum(1 for r in rows if _runner_in_release(r))


_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _protocol_code_bindings(r):
    """(file name, recorded SHA-256) of every .py, .sh or .txt file whose hash the run protocol of a series row records, at
    any depth. The protocol bytes must equal protocol_sha256 of the row. Only keys and 64-hex values are read."""
    p = ROOT / r["protocol_file"]
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != r["protocol_sha256"]:
        raise ValueError(f"{r['protocol_file']} differs from protocol_sha256 of {r['run_id']}")
    out = set()

    def walk(v, key):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, str(k))
        elif isinstance(v, list):
            if len(v) > 500:
                raise ValueError(f"unexpected long list in {r['protocol_file']}")
            for i, x in enumerate(v):
                walk(x, str(i))
        elif isinstance(v, str) and _HEX64.match(v) and key.endswith((".py", ".sh", ".txt")):
            out.add((key.split("/")[-1], v))
    walk(json.loads(raw), "")
    return out


def _binding_kind(name):
    return ("test" if name.startswith("test_") else "runner" if name.startswith("run_") else
            "contract" if name.endswith(".txt") else "module")


def _series_code_claim():
    """Claim of the V3.6 Methods that the runners and modules of every analysis in the series are in the code release.
    Counts the rows of supp_exploratory_series.csv whose recorded runner is in the release (_runner_in_release) and whose
    protocol-bound runner and module files are all files of the release at REL_COMMIT, matched by SHA-256 of their bytes.
    Asserts the expected counts, 30 of 30 rows and 23 of 23 association analyses."""
    rows = _rows(SD / SERF)
    present = set(_rel_blob_sha256().values())
    ok, union = [], set()
    for r in rows:
        bound = _protocol_code_bindings(r)
        union |= bound
        code_ok = all(h in present for name, h in bound if _binding_kind(name) in ("runner", "module"))
        if _runner_in_release(r) and code_ok:
            ok.append(r)
    kinds, missing_kinds = {}, {}
    for name, h in union:
        k = _binding_kind(name)
        kinds[k] = kinds.get(k, 0) + 1
        if h not in present:
            missing_kinds[k] = missing_kinds.get(k, 0) + 1
    n_assoc = sum(1 for r in rows if r["kind"] == "association")
    ok_assoc = sum(1 for r in ok if r["kind"] == "association")
    if (len(ok), len(rows), ok_assoc, n_assoc) != (30, 30, 23, 23):
        raise ValueError(f"series code in the release {len(ok)} of {len(rows)} rows, {ok_assoc} of {n_assoc} association analyses, "
                         f"expected 30 of 30 and 23 of 23")
    note = (f"{ok_assoc} of {n_assoc} association analyses. Distinct files bound by the {len(rows)} protocols (name and SHA-256) "
            + ", ".join(f"{kinds[k]} {k}" for k in sorted(kinds)) + ", of which not in the release "
            + (", ".join(f"{missing_kinds[k]} {k}" for k in sorted(missing_kinds)) or "none")
            + ". Tests and text contracts are not runners or modules")
    return len(ok), len(rows), note


def _with_verify(src, ver):
    src.verify = ver
    return src


A_REF = "The prespecified referral contrast, the net benefit gained by adding the retina"
A_HIR = "and its nominal 90% intervals, calibrated in AI-READI, covered"
A_FAM = "The two extended coefficients and the two paired changes formed a separate"
A_REC = "Applied with the original adjustment set to all 4,506 participants"
A_S1 = "Before it, we had estimated associations of BRAN-derived profiles, from the fold-"
A_S4 = "reported Holm-adjusted P values within their own family of"
A_S5 = "A post hoc Holm correction across 48 positions"
A_IA = "A recorded age that was a multiple of five entered as an interval"
A_MEN = "and in men the primary difference was"
RULES += [
    # Results, Fig. 5 section, the referral contrast (development and official test split)
    R(A_REF, "0.10", H, js(AG08, "cutoffs/below_12/prespecified_claims/threshold")),
    R(A_REF, "12", O, S_HB12),
] + [
    R(A_REF, v, k, js(AG08, DNB + key, note="aggregate releases net benefit at three decimals"))
    for v, k, key in (("0.007", E, "value"), ("0.001", IB, "ci95/0"), ("0.014", IB, "ci95/1"))
] + [
    R(A_REF, v, k, js(AG10, key, note="aggregate releases at four decimals, the fold-0 model is the estimand of SCORING_PROTOCOL_V3.json"))
    for v, k, key in (("-0.0143", E, "results/S3_low_hb_net_benefit/fold0_deployed_estimand/difference_eye_minus_no_eye"),
                      ("-0.0304", IB, "results/S3_low_hb_net_benefit/fold0_deployed_estimand/ci95/0"),
                      ("-0.0003", IB, "results/S3_low_hb_net_benefit/fold0_deployed_estimand/ci95/1"),
                      ("0.0078", E, "results/S3_low_hb_net_benefit/ensemble_descriptive/difference_eye_minus_no_eye"),
                      ("-0.0069", IB, "results/S3_low_hb_net_benefit/ensemble_descriptive/ci95/0"),
                      ("0.0238", IB, "results/S3_low_hb_net_benefit/ensemble_descriptive/ci95/1"))
] + [
    # Results, HiRID, coverage of the native intervals
    R(A_HIR, "90%", H, code("research/bran_hirid_adaptation_h4.py", r'"nominal_interval_level": ([0-9.]+)', conv=lambda s: D(s) * 100,
                             note="H7 applies the AI-READI calibrated 90% radius, IF6 panel g notes")),
    R(A_HIR, "40.6%", P, js(AG25, "report/overall/metrics/native/coverage/estimate", X100)),
    R(A_HIR, "39.5", IB, js(AG25, "report/overall/metrics/native/coverage/ci95/0", X100)),
    R(A_HIR, "41.6%", IB, js(AG25, "report/overall/metrics/native/coverage/ci95/1", X100)),
] + [
    # Results, age check at the four decimals the result files store
    R("Adding the score to logistic models containing age and age squared", v, k, js(AG04[e], key, note="result file stores four decimals"))
    for v, k, e, key in (("0.1419", E, "dm2", "difference_age_plus_retina_minus_age"), ("0.1119", IB, "dm2", "difference_ci95/0"),
                         ("0.0118", E, "oa", "difference_age_plus_retina_minus_age"), ("0.0220", IB, "oa", "difference_ci95/1"),
                         ("0.0153", E, "ear", "difference_age_plus_retina_minus_age"), ("0.0044", IB, "ear", "difference_ci95/0"),
                         ("0.0262", IB, "ear", "difference_ci95/1"))
] + [
    # Discussion, ridge regression
    R("reached similar or lower error for seven of nine values", "seven", C,
      comp("source_csv", SD.name + "/cbc_ed_b_bran_without_retina_minus_ridge.csv and cbc_ed_e_bran_minus_ridge_retinal.csv",
           "count of the nine values with no BRAN-minus-ridge interval below zero in b or in e (panel hidden with retina)",
           _ridge_similar_or_lower)),
    # Methods, liver, the post hoc family and the reconstruction check
    R(A_FAM, "two", C, csv_(LPC, "slot", agg=lambda rs: Decimal(sum(1 for r in rs if r["slot"].endswith("_extended")))), occ=1),
    R(A_FAM, "two", C, csv_(LPC, "slot", agg=lambda rs: Decimal(sum(1 for r in rs if r["slot"].endswith("_change")))), occ=2),
    R(A_FAM, "four", C, js(D123A, "analysis/family_size")),
    R(A_FAM, "98.75%", H, js(D123A, "analysis/interval_percent")),
    R(A_REC, "4,506", C, _with_verify(js(RECON, "headline/bran_stiffness/n"), js(D121A, "effects/effects/bran_stiffness/n"))),
    R(A_REC, "6.08%", E, _with_verify(js(RECON, "headline/bran_stiffness/percent_difference",
                                         note="refitted profile with the original model, repr equal to the stored value"),
                                      js(D121A, "effects/effects/bran_stiffness/percent_difference"))),
    R(A_REC, "2.62%", E, _with_verify(js(RECON, "headline/raw_stiffness/percent_difference",
                                         note="refitted profile with the original model, repr equal to the stored value"),
                                      js(D121A, "effects/effects/raw_stiffness/percent_difference"))),
    # Methods, exploratory series, from Source Data supp_exploratory_series.csv
    R(A_S1, "fold-4", O, _ser("largest r7_fold of the association rows", lambda rs: max(int(r["r7_fold"]) for r in rs))),
    R(A_S1, "fold-0", O, _ser("smallest r7_fold of the association rows", lambda rs: min(int(r["r7_fold"]) for r in rs))),
    R(A_S1, "12", C, _ser("distinct outcome_group of the association rows", lambda rs: len({r["outcome_group"] for r in rs}))),
    R(A_S1, "23", C, _ser("rows with kind association", len)),
    R("further survey questions, one in NHANES and one in KNHANES, stopped before any estimate", "Two", C,
      comp("source_csv", _rel(SD / SERF), "rows with kind stopped (KNHANES and NHANES)",
           lambda: Decimal(sum(1 for r in _rows(SD / SERF) if r["kind"] == "stopped")))),
    R("Each of the 23 analyses had a written protocol.", "23", C, _ser("rows with kind association", len)),
    R(A_S4, "Eighteen", C, _ser("association rows with multiplicity_correction holm",
                                lambda rs: sum(1 for r in rs if r["multiplicity_correction"] == "holm"))),
    R(A_S4, "two", C, _ser("smallest family_size of the holm rows",
                           lambda rs: min(int(r["family_size"]) for r in rs if r["multiplicity_correction"] == "holm")), occ=1),
    R(A_S4, "eight", C, _ser("largest family_size of the holm rows",
                             lambda rs: max(int(r["family_size"]) for r in rs if r["multiplicity_correction"] == "holm"))),
    R(A_S4, "three", C, _ser("association rows with multiplicity_correction bonferroni or simultaneous",
                             lambda rs: sum(1 for r in rs if r["multiplicity_correction"] in ("bonferroni", "simultaneous")))),
    R(A_S4, "two", C, _ser("association rows with multiplicity_correction none (single primary slope, 95% interval)",
                           lambda rs: sum(1 for r in rs if r["multiplicity_correction"] == "none")), occ=2),
    R(A_S5, "48", C, js(XWIN, "family_size", note="post hoc sensitivity table, status posthoc_sensitivity")),
    R(A_S5, "12", C, js(XWIN, "study_order", fn=len)),
    R(A_S5, "eight", C, _ser("association rows with a cross_window_holm_p_48slot value", lambda rs: len(_cw(rs)))),
    R(A_S5, "two", C, _ser("of those with primary_p below 0.05, rows with cross_window_holm_p_48slot of at least 0.05",
                           lambda rs: sum(1 for r in _cw_sig(rs) if D(r["cross_window_holm_p_48slot"]) >= D("0.05")))),
    R(A_S5, "five", C, _ser("rows with a cross_window_holm_p_48slot value and primary_p below 0.05", lambda rs: len(_cw_sig(rs)))),
    R(A_S5, "0.05", O, design("significance level for Holm-adjusted P values", 0.05), occ=1),
    R(A_S5, "0.05", O, design("significance level for Holm-adjusted P values", 0.05), occ=2),
    R("symbol coding, is in the code release beside the liver code", "six", C,
      comp("code_constant", "code release: analysis and research", "association rows of " + SERF + " whose runner_script is in the "
           "release with its recorded runner_sha256", lambda: Decimal(_runners_in_release(_assoc())), "studies D50, D80, D87, D89, D99 and D103")),
    # Methods, INSPIRE age
    R(A_IA, "five", H, code(ISC, r"age%(\d+)==0")),
    R(A_IA, "2.5", H, code(ISC, r"lower\[i\]=max\(0\.,age-([0-9.]+)\)")),
    R(A_IA, "2.4", H, code(ISC, r"upper\[i\]=age\+([0-9.]+);kind\[i\]=1")),
    # Extended Data Fig. 4 legend, the primary contrast in men
    R(A_MEN, "0.007", E, js(AG21, MEN + "/point")),
    R(A_MEN, "-0.007", IB, js(AG21, MEN + "/ci95/0"), occ=2),
    R(A_MEN, "0.020", IB, js(AG21, MEN + "/ci95/1")),
]

# 7e. Rules for numbers that only V3.6 prints. They are appended after every earlier rule, so they never
# take precedence in V3.2 to V3.5. Release reads are git reads at REL_COMMIT.
SCORE = "BRAN_NATMED_PHASE2_2026-10-05/official_test_r7/score/SCORING_PROTOCOL_V3.json"
A_TSH = "the reduction was 0.0343 g/dL with an interval including zero"
A_LIV = "The liver question followed 23 earlier exploratory NHANES association analyses"
A_EYE = "In eye conditions, the three image models given the retina and age scored higher"
A_EST = "The scoring protocol named the five-fold ensemble as primary for hemoglobin error"
A_CGM = "had mean continuous glucose monitoring values that did not follow BMI"
A_250 = "label efficiency at the prespecified 250 labels"
A_SEL = "We kept the first operation of each person and excluded the person"
A_CODE = "The runners and modules of every analysis in the series are in the code release"


def _xwin_bran_sig():
    """BRAN positions of the 48-slot post hoc table in the association analyses it covers, with a within-family Holm P value
    below 0.05. Returns (all such positions, those whose cross-window Holm P value is at least 0.05)."""
    covered = {r["run_id"] for r in _cw(_assoc())}
    slots = _walk(_json(ROOT / XWIN), "slots")
    sig = [s for s in slots if s["study"] in covered and "bran" in s["cell_key"].lower()
           and s["original_within_question_holm_p"] is not None and D(s["original_within_question_holm_p"]) < D("0.05")]
    lost = [s for s in sig if D(s["cross_window_holm_adjusted_p"]) >= D("0.05")]
    return sig, lost


def _score_fold(text):
    m = re.fullmatch(r".*with the fold (\d) deployed model.*", text, re.S)
    if not m:
        raise ValueError("estimand does not name the fold of the deployed model")
    return D(m.group(1))


RULES += [
    # Results, Fig. 5 section, the test-split hemoglobin sentence with one sign convention (values are negations of the keys)
    R(A_TSH, v, k, js(AG10, key, NEG, note="aggregate releases this contrast at four decimals, printed as a reduction"))
    for v, k, key in (("0.0343", E, "results/S2_hb_from_eye/fold0_sensitivity/difference_eye_minus_no_eye"),
                      ("-0.0055", IB, "results/S2_hb_from_eye/fold0_sensitivity/ci95/1"),
                      ("0.0755", IB, "results/S2_hb_from_eye/fold0_sensitivity/ci95/0"))
] + [
    # Results, liver paragraph, the series before the liver question
    R(A_LIV, "23", C, _ser("rows with kind association (all NHANES, all with run_date before the liver row D121)",
                           lambda rs: len(rs) if all(r["population"] == "NHANES" for r in rs) and all(
                               r["run_date"] < [x for x in _rows(SD / SERF) if x["run_id"] == "D121"][0]["run_date"] for r in rs) else -1)),
    # Results, foundation-model section, eye conditions by family (Fig. 4c)
    R(A_EYE, "three", C, csv_(F4C, "arm_key", {"family_key": "eye"}, agg=lambda rs: Decimal(len(rs)))),
    R(A_EYE, "0.717", E, csv_(F4C, "auroc", {"family_key": "eye"}, "min")),
    R(A_EYE, "0.719", E, csv_(F4C, "auroc", {"family_key": "eye"}, "max")),
    R(A_EYE, "0.703", E, csv_(F3C, "auroc", {"family": "Eye", "arm": "BRAN embedding"},
                              note="Source Data stores this family value at three decimals only (PROVENANCE gap 3)",
                              verify=js(AG03, "results/absolute/groups/eye/arms/bran_combined_state/auroc"))),
    # Methods, blood-count completion, the estimands named by the scoring protocol
    R(A_EST, "five", C, js(SCORE, "models/ensemble", fn=lambda s: 5 if s.startswith("mean of the five fold-model probabilities") else None,
                           note="models/ensemble, and secondary/S2_hb_from_eye/sensitivity names the fold 0 deployed model")),
    R(A_EST, "fold-0", O, js(SCORE, "secondary/S3_low_hb_net_benefit/estimand", fn=_score_fold,
                             note="the five-fold mean is the descriptive contrast (secondary/S3_low_hb_net_benefit/descriptive)")),
    # Methods, exploratory series, the cross-study Holm sentence counts BRAN positions, not analyses
    R(A_S5, "seven", C, comp("aggregate", XWIN, "slots of the covered association analyses whose cell_key names bran and whose "
                             "original_within_question_holm_p is below 0.05", lambda: Decimal(len(_xwin_bran_sig()[0])))),
    R(A_S5, "three", C, comp("aggregate", XWIN, "of those, slots whose cross_window_holm_adjusted_p is at least 0.05",
                             lambda: Decimal(len(_xwin_bran_sig()[1])))),
    # Results, obesity paragraph, reworded
] + [
    R(A_CGM, v, E, csv_("fig5b_groups.csv", col, {"group": g}, verify=tsv(AG14, {"role": "evaluation", "route": "combined",
                                                                                "combined_reference_group": gi, "measure": m}, "mean")))
    for v, g, gi, col, m in (("138.58", "Group C", "2", "mean_cgm_glucose", "raw_cgm"), ("35.16", "Group C", "2", "mean_bmi", "bmi"),
                             ("133.82", "Group B", "1", "mean_cgm_glucose", "raw_cgm"), ("38.50", "Group B", "1", "mean_bmi", "bmi"))
] + [
    # Extended Data Fig. 4 legend, the prespecified label size of the key secondary
    R(A_250, "250", H, js(AG21P, "parameters/key_secondaries/label_efficiency/size",
                          note="IF6 panel e names the key secondary at 250 labels")),
    # Methods, INSPIRE, reworded selection sentence
    R(A_SEL, "6", H, code(ISC, r"and asa_text!='(\d)'\)", note="select_operations excludes ASA class 6")),
]


class WordClaim:
    """A claim printed as a quantifier word (for example "every"). src returns (items satisfying, items, note)."""
    def __init__(self, anchor, word, kind, stype, path, key, src):
        self.anchor, self.word, self.kind, self.stype, self.path, self.key, self.src = anchor, word, kind, stype, path, key, src
        self.used = 0


WORD_CLAIMS = [
    WordClaim(A_CODE, "every", C, "code_constant", f"code release at {REL_COMMIT} (git ls-tree and git cat-file) and "
              f"{_rel(SD / SERF)} with the run protocols it names",
              "rows whose runner_sha256 is a file of that name under analysis/ or research/ and whose protocol-bound runner and "
              "module files (code_sha256 keys ending .py or .sh, not test_) are all files of the commit, matched by SHA-256",
              _series_code_claim),
]

# (label, minuend, subtrahend, printed difference), each as (sentence anchor, printed value)
ARITH = [
    ("Fig. 2 text, retina added", ("the native prediction heads achieved a macro AUROC of 0.703", "0.703"),
     ("the native prediction heads achieved a macro AUROC of 0.703", "0.687"), ("increased macro AUROC by 0.016", "0.016")),
    ("Fig. 2 text, clinical added", ("the native prediction heads achieved a macro AUROC of 0.703", "0.703"),
     ("the native prediction heads achieved a macro AUROC of 0.703", "0.633"), ("increased macro AUROC by 0.016", "0.070")),
    ("Age check, type 2 diabetes", ("Adding the score to logistic models", "0.671"), ("Adding the score to logistic models", "0.529"),
     ("Adding the score to logistic models", ("0.142", "0.1419"))),
    ("Age check, osteoporosis", ("Adding the score to logistic models", "0.724"), ("Adding the score to logistic models", "0.712"),
     ("Adding the score to logistic models", ("0.012", "0.0118"))),
    ("Age check, hearing impairment", ("Adding the score to logistic models", "0.777"), ("Adding the score to logistic models", "0.761"),
     ("Adding the score to logistic models", ("0.015", "0.0153"))),
    ("All-input contrast, gradient boosting", ("BRAN reached a macro AUROC of 0.703, compared with 0.680", "0.703"),
     ("BRAN reached a macro AUROC of 0.703, compared with 0.680", "0.680"), ("The paired differences (Source Data)", "0.023")),
    ("All-input contrast, median imputation (text says computed before rounding)", ("BRAN reached a macro AUROC of 0.703, compared with 0.680", "0.703"),
     ("BRAN reached a macro AUROC of 0.703, compared with 0.680", "0.695"), ("The paired differences (Source Data)", "0.007")),
    ("All-input contrast, MICE", ("BRAN reached a macro AUROC of 0.703, compared with 0.680", "0.703"),
     ("BRAN reached a macro AUROC of 0.703, compared with 0.680", "0.687"), ("The paired differences (Source Data)", "0.016")),
    ("All-input contrast, late fusion (text says computed before rounding)", ("BRAN reached a macro AUROC of 0.703, compared with 0.680", "0.703"),
     ("BRAN reached a macro AUROC of 0.703, compared with 0.680", "0.701"), ("The paired differences (Source Data)", "0.001")),
    ("Raw clinical values within 0.004 of the embedding", ("The slate horizontal line marks the BRAN embedding", "0.695"),
     ("Raw clinical values with age reached 0.691", "0.691"), (("Raw clinical values with age pass through no label-trained", "Raw clinical values with age, which pass through no label-trained"), "0.004")),
    ("Retina only, RETFound-Green above BRAN retinal-only", ("the combined BRAN embedding achieved a macro AUROC of 0.695", "0.641"),
     ("scored above BRAN's retinal-only embedding (0.623)", "0.623"), ("scored above BRAN's retinal-only embedding (0.623)", "0.018")),
    ("Retina only, DINOv3 above BRAN retinal-only", ("the combined BRAN embedding achieved a macro AUROC of 0.695", "0.640"),
     ("scored above BRAN's retinal-only embedding (0.623)", "0.623"), ("scored above BRAN's retinal-only embedding (0.623)", "0.016")),
    ("Retina only, VisionFM above BRAN retinal-only", ("the combined BRAN embedding achieved a macro AUROC of 0.695", "0.644"),
     ("scored above BRAN's retinal-only embedding (0.623)", "0.623"), ("scored above BRAN's retinal-only embedding (0.623)", "0.021")),
    ("Fig. 4 legend, smallest gain (Labrador)", ("the combined BRAN embedding achieved a macro AUROC of 0.695", "0.695"),
     ("the combined BRAN embedding achieved a macro AUROC of 0.695", "0.663"), ("Paired gains of BRAN over the foundation models", "0.032")),
    ("Fig. 4 legend, largest gain (DINOv3)", ("the combined BRAN embedding achieved a macro AUROC of 0.695", "0.695"),
     ("the combined BRAN embedding achieved a macro AUROC of 0.695", "0.640"), ("Paired gains of BRAN over the foundation models", "0.056")),
    ("VisionFM combined gap", ("the combined BRAN embedding achieved a macro AUROC of 0.695", "0.695"),
     (("The model combining VisionFM embeddings", "The model combining all 3,072 VisionFM features"), "0.668"),
     (("The model combining VisionFM embeddings", "The model combining all 3,072 VisionFM features"), "0.027")),
    ("VisionFM 64-component combined gap", ("the combined BRAN embedding achieved a macro AUROC of 0.695", "0.695"),
     ("With VisionFM reduced to 64 principal components", "0.697"), ("With VisionFM reduced to 64 principal components", "-0.002")),
    ("Digestive problems and obesity cosine increase", ("Their cosine similarity changed from", "0.011"),
     ("Their cosine similarity changed from", "-0.506"), ("Their cosine similarity changed from", "0.518")),
    ("Lowest hemoglobin band bias", ("Mean estimates rose with measured hemoglobin", "12.920"),
     ("Mean estimates rose with measured hemoglobin", "10.306"), ("so the lowest band was overestimated by 2.614", "2.614")),
    ("INSPIRE gain over context", ("predicted postoperative hospital mortality with an AUROC of 0.942", "0.942"),
     (("This exceeded context alone, which achieved 0.869", "The difference from context alone (0.869)"), "0.869"),
     (("This exceeded context alone, which achieved 0.869", "The difference from context alone (0.869)"), "0.073")),
    ("INSPIRE primary, blood tests with context", ("predicted postoperative hospital mortality with an AUROC of 0.942", "0.942"),
     ("The prespecified primary comparison with raw blood measurements", "0.930"),
     ("The prespecified primary comparison with raw blood measurements", "0.013")),
    ("HiRID local fit difference", (("BRAN embeddings matched raw measurements (MAE 1.633", "gave similar errors (MAE 1.633"), "1.633"),
     (("BRAN embeddings matched raw measurements (MAE 1.633", "gave similar errors (MAE 1.633"), "1.634"),
     (("BRAN embeddings matched raw measurements (MAE 1.633", "gave similar errors (MAE 1.633"), "-0.001")),
]

GLOBAL = [
    G("95%", O, S_95),
    G("1,928", C, S_N1928),
    G("26", C, S_26, ctx=r"26 (self-reported |recorded )?conditions|26 detection targets|over 26"),
    G("nine", C, S_9, ctx=r"nine (complete blood count|values|measurements|CBC|erased|estimates)"),
    G("five", C, S_FOLDS, ctx=r"five-fold"),
    G("4.0", O, ext("Font Awesome Free license, CC BY 4.0, fontawesome.com/license/free; not checked in this pass")),
]


# 7f. Rules for the shortened legends of V3.11. The numbers and their sources are the same as in
# the V3.10 legend rules above. Only the sentence wording changed, so these rules anchor on the new sentences.
RULES += [
    R("Large points are family means with paired 95% intervals from 1,000", "1,000", H, S_BOOT_A3),
    R("Whiskers on BRAN are 95% intervals from 1,000 bootstrap draws", "1,000", H, S_BOOT_AG05),
    R("BRAN minus each comparator, averaged over five patterns", "five", C, S_PAT5),
    R("BRAN minus each comparator, averaged over five patterns", "25%", H, S_RATE["25%"]),
    R("BRAN minus each comparator, averaged over five patterns", "50%", H, S_RATE["50%"]),
    R("BRAN minus each comparator, averaged over five patterns", "75%", H, S_RATE["75%"]),
    R("Bars start at 0.50, the AUROC of random ranking", "0.50", O, design("AUROC of a random ranking", 0.5)),
    R("Error bars, 95% intervals from 1,000 participant bootstrap draws", "1,000", H, S_BOOT_AG03),
    R("the dotted line 12 g/dL", "12", O, csv_(CRI, "reference_low", {"value_key": "hemoglobin", "sex_key": "female"})),
    R("Error bars, 95% intervals from 1,000 paired bootstrap draws of participants within outer folds", "1,000", H, S_BOOT_AG06),
    R("Lines link each profile to its three most similar profiles", "three", H,
      js(AG12, "declarations/edge_rule", fn=lambda s: Decimal(3) if "top3" in s else None)),
    R("c, Percent difference in geometric mean liver stiffness per discovery SD", "98.75%", H, S_9875),
    R("The slate line marks the BRAN embedding (0.695)", "0.695", E, csv_(ED1R, "auroc", {"model": "BRAN embedding"}), claim="BRAN embedding macro"),
    R("Whiskers, 95% intervals from 1,000 participant bootstrap draws", "1,000", H, S_BOOT_AG03),
    R("the last two chosen after the results were seen", "two", C, enum(["VisionFM PCA-64 logistic combined", "DINOv3 perceptron combined"])),
    R("c, Hemoglobin MAE below 12 g/dL.", "12", O, S_HB12),
    R("Error bars, 95% intervals from 1,000 paired bootstrap draws of participants within folds, in at least 1,880", "1,000", H, S_BOOT_AG06),
    R("Error bars, 95% intervals from 1,000 paired bootstrap draws of participants within folds, in at least 1,880", "1,880", C,
      csv_("cbc_ed_a_mae_relative_to_median.csv", "n_at_least", agg=lambda rows: min(D(r["n_at_least"]) for r in rows))),
    R("Error bars, 95% intervals from 1,000 paired bootstrap draws of participants within folds, in at least 1,880", "160", C,
      csv_("cbc_ed_c_low_hemoglobin.csv", "n_at_least", agg=lambda rows: min(D(r["n_at_least"]) for r in rows))),
    R("Error bars, 95% intervals from 1,000 paired bootstrap draws of participants within folds, in at least 1,880", "12", O, S_HB12),
    R("b, KNHANES, macro AUROC for seven self-reported diagnoses", "seven", C, S_K7),
    R("b, KNHANES, macro AUROC for seven self-reported diagnoses", "5,600", C, S_K5600),
    R("b, KNHANES, macro AUROC for seven self-reported diagnoses", "50%", H, design("KNHANES pattern drop50", 50, path=AG21, key="pattern drop50")),
    R("The dotted line marks the prespecified noninferiority margin (−0.010)", "-0.010", H, S_KMARGIN),
    R("so the two are not paired", "two", C, enum(["direct use (H5)", "local fit (H6)"])),
    R("Upper plots show estimates and lower plots paired differences, BRAN minus comparator", "1,000", H, S_BOOT_K),
    R("Upper plots show estimates and lower plots paired differences, BRAN minus comparator", "two", C, js(AG22, "historical_report/policy/multiplicity_comparisons")),
]


# 7g. Rules for the V3.14 legends and AI usage statement. Sources as in the earlier rules.
RULES += [
    R("as clinical fields are removed at random, for BRAN and four comparators", "four", C, S_COMP4),
    R("b, Macro AUROC averaged over five patterns of missing data", "five", C, S_PAT5),
    R("on the BRAN embedding and on four single-modality foundation models", "four", C, S_FMS),
    R("each linked to its three most similar profiles", "three", H,
      js(AG12, "declarations/edge_rule", fn=lambda s: Decimal(3) if "top3" in s else None)),
    R("c, Liver stiffness per SD of a clinical-only profile", "98.75%", H, S_9875),
    R("The line marks the BRAN embedding (0.695)", "0.695", E, csv_(ED1R, "auroc", {"model": "BRAN embedding"}), claim="BRAN embedding macro"),
    R("Error bars, 95% CIs, in at least 1,880 development participants", "1,880", C,
      csv_("cbc_ed_a_mae_relative_to_median.csv", "n_at_least", agg=lambda rows: min(D(r["n_at_least"]) for r in rows))),
    R("Error bars, 95% CIs, in at least 1,880 development participants", "160", C,
      csv_("cbc_ed_c_low_hemoglobin.csv", "n_at_least", agg=lambda rows: min(D(r["n_at_least"]) for r in rows))),
    R("Error bars, 95% CIs, in at least 1,880 development participants", "12", O, S_HB12),
    R("These were Claude Opus 5.5 and Claude Fable 5.2", "5.5", O,
      ext("model name claude-opus-5-5 in the local Claude Code session logs of this project")),
    R("These were Claude Opus 5.5 and Claude Fable 5.2", "5.2", O,
      ext("model name claude-fable-5-2 in the local Claude Code session logs of this project")),
]


# 7h. Rules for the V3.15 sentences. Sources as in the earlier rules, plus two new aggregate tables,
# ed1_bran_state_by_input.csv and fig5d_injury_negative_control.csv.
ED1S = "ed1_bran_state_by_input.csv"
INJ = "fig5d_injury_negative_control.csv"


def _ridge_lower_low_bands(rows):
    by = {}
    for r in rows:
        if r["arm_key"] in ("ridge_noncbc_pca64_age", "bran_i_cbc_hidden_with_retina") and r["mae_g_dl"]:
            by.setdefault(int(r["band_order"]), {})[r["arm_key"]] = D(r["mae_g_dl"])
    n = 0
    for b in sorted(by):
        if by[b]["ridge_noncbc_pca64_age"] < by[b]["bran_i_cbc_hidden_with_retina"]:
            n += 1
        else:
            break
    return Decimal(n)


RULES += [
    R("did not exceed one of the clinical-only embedding (0.695 against 0.696", "0.695", E,
      csv_(ED1S, "auroc", {"arm_key": "bran_combined_state"})),
    R("did not exceed one of the clinical-only embedding (0.695 against 0.696", "0.696", E,
      csv_(ED1S, "auroc", {"arm_key": "bran_clinical_state"})),
    R("An injury mortality negative control was inconclusive (HR", "1.061", E,
      csv_(INJ, "hazard_ratio", {"model": "Base adjustment"})),
    R("An injury mortality negative control was inconclusive (HR", "0.794", IB,
      csv_(INJ, "ci_low", {"model": "Base adjustment"})),
    R("An injury mortality negative control was inconclusive (HR", "1.419", IB,
      csv_(INJ, "ci_high", {"model": "Base adjustment"})),
    R("combined models reduced to 64 principal components scored slightly above it", "64", H,
      js(AG03, "layout/pca_dims", fn=lambda v: 64 if 64 in v else None)),
    R("With clinical values, 64 retinal components and age, ridge correlations were", "64", H,
      design("ridge comparator arm ridge_noncbc_pca64_age", 64, path=SD.name + "/" + F5C, key="arm_key ridge_noncbc_pca64_age")),
    R("With clinical values, 64 retinal components and age, ridge correlations were", "0.574", E,
      csv_(F5C, "pearson_r", {"value_key": "hemoglobin", "arm_key": "ridge_noncbc_pca64_age"})),
    R("With clinical values, 64 retinal components and age, ridge correlations were", "0.547", E,
      csv_(F5C, "pearson_r", {"value_key": "hct", "arm_key": "ridge_noncbc_pca64_age"})),
    R("With clinical values, 64 retinal components and age, ridge correlations were", "0.553", E,
      csv_(F5C, "pearson_r", {"value_key": "hemoglobin", "arm_key": "bran_i_cbc_hidden_with_retina"})),
    R("With clinical values, 64 retinal components and age, ridge correlations were", "0.517", E,
      csv_(F5C, "pearson_r", {"value_key": "hct", "arm_key": "bran_i_cbc_hidden_with_retina"})),
    R("With clinical values, 64 retinal components and age, ridge correlations were", "four", C,
      csv_(F5D, "mae_g_dl", agg=_ridge_lower_low_bands)),
    R("and tested in 4,506 participants surveyed in 2021 to 2023", "4,506", C, tsv(AG17, {"slot": "bran_stiffness"}, "n")),
    R("and with liver tests added in a post hoc subset of 4,416", "4,416", C, tsv(AG18, {"slot": "bran_extended"}, "n")),
    R("the scripts that rebuild and check all nine figures", "nine", C,
      enum([f"Fig. {i}" for i in range(1, 6)] + [f"Extended Data Fig. {i}" for i in range(1, 5)])),
]


# 7i. Rules for the V3.16 sentences. New aggregate table ed1_bran_minus_combined.csv, the other
# sources as in the earlier rules.
BMC = "ed1_bran_minus_combined.csv"
ED1CS = "ed1_condition_set_sensitivity.csv"
PRIM = {"family_key": "primary_native_minus_tuned_logistic", "condition_set": "All 26 conditions"}


def _late_fusion_above(rows):
    pats = [r["pattern_key"] for r in rows if r["comparator"] == "Late fusion" and r["interval_vs_zero"] == "above"
            and r["pattern_key"].startswith("clinical_drop")]
    return Decimal(pats[0].replace("clinical_drop", "")) if len(pats) == 1 else None


RULES += [
    R("BRAN had the highest macro AUROC point estimate among the five evaluated methods, with paired intervals", "50%", C,
      csv_("missing_fields_paired_by_pattern.csv", "estimate", agg=_late_fusion_above)),
    R("In the development cohort, BRAN's native heads (0.703) exceeded", "0.703", E,
      csv_("fig3a_macro_auroc.csv", "auroc", {"arm_key": "bran_native_heads"})),
    R("In the development cohort, BRAN's native heads (0.703) exceeded", "four", C,
      csv_(ED1CS, "estimate", PRIM, agg=lambda rows: Decimal(sum(r["comparator_key"] != "raw_clinical_age" for r in rows)))),
    R("In the development cohort, BRAN's native heads (0.703) exceeded", "0.008", E, csv_(ED1CS, "estimate", PRIM, agg="min")),
    R("In the development cohort, BRAN's native heads (0.703) exceeded", "0.035", E, csv_(ED1CS, "estimate", PRIM, agg="max")),
    R("None of the 11 combined models", "11", C, csv_(BMC, "bran_minus_combined", agg=lambda rows: Decimal(len(rows)))),
    R("Six, including all three reduced to 64 principal components, performed at the same level", "Six", C,
      csv_(BMC, "bran_minus_combined", agg=lambda rows: Decimal(sum(r["interval_vs_zero"] == "includes zero" for r in rows)))),
    R("Six, including all three reduced to 64 principal components, performed at the same level", "three", C,
      csv_(BMC, "bran_minus_combined", agg=lambda rows: Decimal(sum(r["interval_vs_zero"] == "includes zero"
                                                                   and r["combined_model"].startswith("64") for r in rows)))),
    R("Six, including all three reduced to 64 principal components, performed at the same level", "64", H,
      js(AG03, "layout/pca_dims", fn=lambda v: 64 if 64 in v else None)),
    R("Six, including all three reduced to 64 principal components, performed at the same level", "five", C,
      csv_(BMC, "bran_minus_combined", agg=lambda rows: Decimal(sum(r["interval_vs_zero"] == "above zero" for r in rows)))),
    R("b, BRAN minus ridge given the same inputs plus 64 retinal components", "64", H,
      design("ridge comparator arm ridge_noncbc_pca64_age", 64, path=SD.name + "/" + F5C, key="arm_key ridge_noncbc_pca64_age")),
    R("Below 12 g/dL, BRAN without the retina had higher error than ridge", "12", O, S_HB12),
    R("Below 12 g/dL, BRAN without the retina had higher error than ridge", "0.196", E,
      csv_("cbc_ed_c_low_hemoglobin.csv", "estimate", {"arm_key": "without_retina_minus_ridge"})),
    R("Below 12 g/dL, BRAN without the retina had higher error than ridge", "0.084", IB,
      csv_("cbc_ed_c_low_hemoglobin.csv", "ci_low", {"arm_key": "without_retina_minus_ridge"})),
    R("Below 12 g/dL, BRAN without the retina had higher error than ridge", "0.279", IB,
      csv_("cbc_ed_c_low_hemoglobin.csv", "ci_high", {"arm_key": "without_retina_minus_ridge"})),
]


# 7j. Rules for the V3.17 sentences that state results not printed before. New table
# ed1_bran_minus_single_fm.csv, the other sources as in the earlier rules.
BMS = "ed1_bran_minus_single_fm.csv"
MFP = "missing_fields_paired_by_pattern.csv"


def _late_fusion_level(which):
    def f(rows):
        lv = sorted(int(r["pattern_key"].replace("clinical_drop", "")) for r in rows
                    if r["comparator"] == "Late fusion" and r["pattern_key"].startswith("clinical_drop")
                    and r["interval_vs_zero"] == which)
        return lv
    return f


def _site_above_zero(v):
    n = sum(1 for e in ("mhoccur_ear", "mhoccur_oa", "mhterm_dm2") if D(v[e]["age_site"]["difference_ci95"][0]) > 0)
    return n


ALLCLIN = {"pattern_key": "all_clinical_hidden"}
RULES += [
    R("and all three intervals stayed above zero when indicators for clinical site were added", "three", C,
      js(AG04S, "", fn=_site_above_zero)),
    R("Late fusion was the closest comparator, and BRAN's paired interval against it lay above zero at", "50%", C,
      csv_(MFP, "estimate", agg=lambda rows: Decimal(_late_fusion_level("above")(rows)[0])
           if len(_late_fusion_level("above")(rows)) == 1 else None)),
    R("Late fusion was the closest comparator, and BRAN's paired interval against it lay above zero at", "25%", C,
      csv_(MFP, "estimate", agg=lambda rows: Decimal(_late_fusion_level("includes")(rows)[0]))),
    R("Late fusion was the closest comparator, and BRAN's paired interval against it lay above zero at", "75%", C,
      csv_(MFP, "estimate", agg=lambda rows: Decimal(_late_fusion_level("includes")(rows)[-1]))),
    R("With all clinical measurements removed, BRAN exceeded all four comparators by", "four", C,
      csv_(MFP, "estimate", ALLCLIN, agg=lambda rows: Decimal(sum(r["interval_vs_zero"] == "above" for r in rows)))),
    R("With all clinical measurements removed, BRAN exceeded all four comparators by", "0.008", E, csv_(MFP, "estimate", ALLCLIN, agg="min")),
    R("With all clinical measurements removed, BRAN exceeded all four comparators by", "0.027", E, csv_(MFP, "estimate", ALLCLIN, agg="max")),
] + [
    R("and each paired gain had an interval above zero, from 0.032", v, k, csv_(BMS, col, {"foundation_model": fm}))
    for v, k, col, fm in (("0.032", E, "bran_minus_foundation_model", "Labrador"), ("0.022", IB, "ci_low", "Labrador"),
                          ("0.042", IB, "ci_high", "Labrador"), ("0.056", E, "bran_minus_foundation_model", "DINOv3"),
                          ("0.047", IB, "ci_low", "DINOv3"), ("0.065", IB, "ci_high", "DINOv3"))
]


# 7k. Rules for the V3.21 sentences. They cover the retina-removed pattern, the earlier fixed-penalty foundation-model
# benchmark (F1), the KNHANES key secondary estimates, the official-test endpoint rule and the breakdown of the combined
# models.
F1A = "BRAN_R7_INFORMATION_MATCHED_F1_ATTEMPT2/aggregate.json"
F1_COMBINED = ("retfound_green_clinical_age", "visionfm_last4_clinical_age", "dinov3_generic_clinical_age",
               "labrador_clinical_retinal_age")
OTS = "analysis/official_test_r7/BRAN_NATMED_PHASE2_2026-10-05/official_test_r7/score/ots_protocol.py"
NORET = "With the retina removed, BRAN performed at the same level as gradient boosting"
F1S = "In that benchmark the BRAN embedding (0.675) exceeded the four combined models with all features"
KS = "With 250 fitting labels, BRAN performed at the same level as logistic regression"
ELEVEN = "(four with all features, three reduced to 64 principal components and four with perceptron readouts)"


def _bmc_count(prefix):
    return csv_(BMC, "bran_minus_combined", agg=lambda rows: Decimal(sum(r["combined_model"].startswith(prefix) for r in rows)))


RULES += [
    R(NORET, v, k, csv_(MFP, col, {"pattern_key": "no_retina", "contrast_key": ck}), occ=occ)
    for v, k, col, ck, occ in (
        ("0.002", E, "estimate", "BRAN_minus_GBM", 1), ("-0.005", IB, "ci95_low", "BRAN_minus_GBM", None),
        ("0.009", IB, "ci95_high", "BRAN_minus_GBM", None),
        ("0.005", E, "estimate", "BRAN_minus_MICE_LR", None), ("-0.001", IB, "ci95_low", "BRAN_minus_MICE_LR", None),
        ("0.011", IB, "ci95_high", "BRAN_minus_MICE_LR", None),
        ("-0.004", E, "estimate", "BRAN_minus_MEDIAN_LR", None), ("-0.008", IB, "ci95_low", "BRAN_minus_MEDIAN_LR", None),
        ("0.002", IB, "ci95_high", "BRAN_minus_MEDIAN_LR", 2),
        ("-0.012", E, "estimate", "BRAN_minus_LATE_FUSION", None), ("-0.016", IB, "ci95_low", "BRAN_minus_LATE_FUSION", None),
        ("-0.007", IB, "ci95_high", "BRAN_minus_LATE_FUSION", None))
] + [
    R("the 24 conditions with at least 20 cases and 20 noncases", "20", H, code(OTS, r"MIN_PER_CLASS = (\d+)")),
    R(ELEVEN, "four", C, _bmc_count("All features, logistic"), occ=1),
    R(ELEVEN, "three", C, _bmc_count("64 principal components")),
    R(ELEVEN, "64", H, js(AG03, "layout/pca_dims", fn=lambda v: 64 if 64 in v else None)),
    R(ELEVEN, "four", C, _bmc_count("All features, perceptron"), occ=2),
    R("or used perceptron readouts for all four combined models", "four", C, _bmc_count("All features, perceptron")),
    R(F1S, "0.675", E, js(F1A, "results/macro/arms/bran_combined_state/auroc")),
    R(F1S, "four", C, js(F1A, "results/primary_comparisons", fn=lambda v: sum(1 for x in v if x in F1_COMBINED))),
    R(F1S, "0.034", E, js(F1A, "results/macro/paired_differences", fn=lambda v: min(v[a]["delta"] for a in F1_COMBINED))),
    R(F1S, "0.060", E, js(F1A, "results/macro/paired_differences", fn=lambda v: max(v[a]["delta"] for a in F1_COMBINED))),
    R(F1S, "-0.0089", E, js(F1A, "results/macro/paired_differences/raw_clinical_age/delta")),
    R(F1S, "-0.0179", IB, js(F1A, "results/macro/paired_differences/raw_clinical_age/ci95/0")),
    R(F1S, "0.0001", IB, js(F1A, "results/macro/paired_differences/raw_clinical_age/ci95/1")),
    R("the two INSPIRE comparisons used Bonferroni-adjusted intervals", "two", C,
      code("research/bran_inspire_adaptation_v1.py", r'"multiplicity_comparisons": (\d+)')),
    R(KS, "250", H, js(AG21, "results/label_efficiency/sizes", fn=lambda v: 250 if "250" in v else None)),
    R(KS, "0.0005", E, js(AG21, "results/key_secondaries/label_efficiency/point")),
    R(KS, "-0.0032", IB, js(AG21, "results/key_secondaries/label_efficiency/ci95/0")),
    R(KS, "0.0040", IB, js(AG21, "results/key_secondaries/label_efficiency/ci95/1")),
    R(KS, "0.400", PV, table_row(IF6, "e", {"block": "key secondary, label efficiency"}, "holm_adjusted_p_one_sided")),
    R(KS, "0.040", E, js(AG21, "results/key_secondaries/hb/estimate")),
    R(KS, "0.029", IB, js(AG21, "results/key_secondaries/hb/ci95/0")),
    R(KS, "0.051", IB, js(AG21, "results/key_secondaries/hb/ci95/1")),
    R(KS, "0.05", H, js(AG21, "results/key_secondaries/hb/margin_g_dl")),
    R(KS, "0.084", PV, table_row(IF6, "e", {"block": "key secondary, haemoglobin error g/dL"}, "holm_adjusted_p_one_sided")),
]


# 7l. Rule for the V3.22 sentence added to the modality section, the native-head gain over raw clinical values with
# age, read from the same table as the native-head comparison.
NHG = "Against a logistic model on raw clinical values with age, the gain from BRAN"
CSS = "ed1_condition_set_sensitivity.csv"
NHG_ROW = {"family_key": "primary_native_minus_tuned_logistic", "comparator_key": "raw_clinical_age", "n_conditions": "26"}
RULES += [R(NHG, v, k, csv_(CSS, col, NHG_ROW)) for v, k, col in (("0.011", E, "estimate"), ("0.004", IB, "ci95_low"),
                                                                     ("0.018", IB, "ci95_high"))]
RULES += [R("as the IU/L the encoder uses, although the two are the same", "two", C, enum(["U/L", "IU/L"],
             note="the recorded unit and the unit the encoder uses"))]


# 7m. Rules for the V3.24 obesity sentences. The recovery contrasts are printed at three decimals
# from the same sources as before, and the Methods state the stability medians of the full pipeline and of the
# fixed-layout diagnostic from the diagnostic report.
OB_RAW = "lowering log loss by 0.170 bits per person relative to raw clinical values"
OB_G = "and by 0.155 bits relative to age, BMI, glucose and HbA1c"
OB_STAB = "Rerunning the whole pipeline gave medians of"
OB_SET = "We had set a median adjusted Rand index of at least 0.75 over 20 resampled refits"
RULES += [
    R(OB_RAW, v, k, js(OBRA, f"result/recovery/eye_increment_contrasts/raw/{key}", note="prespecified primary contrast"))
    for v, k, key in (("0.170", E, "mean_logloss_reduction"), ("-0.053", IB, "ci95/0"), ("0.391", IB, "ci95/1"))
] + [
    R(OB_G, v, k, tsv(AG15, {"contrast": "G"}, col, note="secondary contrast"))
    for v, k, col in (("0.155", E, "mean_logloss_reduction"), ("-0.028", IB, "ci95_low"), ("0.330", IB, "ci95_high"))
] + [
    R(OB_STAB, v, E, tsv(AG16, {"role": role}, col))
    for v, role, col in (("0.61", "characterization", "full_pipeline_ari_q500"), ("0.66", "evaluation", "full_pipeline_ari_q500"),
                         ("0.95", "characterization", "fixed_geometry_ari_q500"), ("0.94", "evaluation", "fixed_geometry_ari_q500"))
] + [
    R(OB_SET, "0.75", H, code("analysis/obesity_groups/bran_r7_obesity_modality_v1.py", r"MIN_STABILITY_MEDIAN = ([0-9.]+)")),
    R(OB_SET, "20", C, tsv(AG16, {"role": "characterization"}, "full_pipeline_successful_bootstraps",
                         note="resampled refits of the full pipeline, 20 in each role")),
]


# 7n. Rules for the V3.25 sentences. V3.25 rewords several number-bearing sentences, which sentence_aliases.json maps
# to their V3.23 wording. These rules cover the counts that are new.
AG_EYE = "BRAN_OVERNIGHT_2026-10-01/eye_blood_completion/EXECUTE_ATTEMPT1/aggregate.json"


def _cbc_ties(contrast):
    """Blood count values whose paired MAE difference for the named contrast has a 95% interval that includes zero
    (development participants with a retinal photograph)."""
    reg = _json(ROOT / AG_EYE)["regression"]["cbc_cohort_with_retina"]
    n = 0
    for field, v in reg.items():
        lo, hi = v["contrasts"][contrast]["delta_mae"]["ci95"]
        n += int(lo <= 0 <= hi)
    assert len(reg) == 9
    return Decimal(n)


def _cbc_eye_ties():
    """BRAN with minus without the retina."""
    return _cbc_ties("i_minus_ii")


_MSV = re.search(r"_V3\.(\d+)_", MS.name)
# The Introduction sentence with "aligns the two modalities" is unchanged since V3.15, where it went unsourced. Its rule
# applies from V3.25 on, so the ledgers of V3.15 to V3.24 reproduce byte for byte.
if _MSV and int(_MSV.group(1)) >= 25:
    RULES += [R("aligns the two modalities", "two", C, enum(["retinal photographs", "routine laboratory tests"]))]
RULES += [
    R("Of these, 33 come from blood tests", "33", C, S_33),
    R("beyond these three markers", "three", C, enum(["platelet count", "albumin", "bilirubin"])),
    R("averaged over the five missingness patterns, BRAN exceeded the prespecified", "five", C, S_PAT5),
    R("Against ridge regression given the same inputs, with the retina as 64 principal components", "64", H,
      design("ridge comparator arm ridge_noncbc_pca64_age", 64, path=AG_EYE, key="contrast i_minus_ridge_noncbc_pca64_age")),
    R("Against ridge regression given the same inputs, with the retina as 64 principal components", "five", C,
      comp("aggregate", AG_EYE, "count of the nine blood count values whose paired MAE difference, BRAN with retina "
           "minus ridge on the same inputs with 64 retinal components, has a 95% interval including zero",
           lambda: _cbc_ties("i_minus_ridge_noncbc_pca64_age"))),
    R("in the clinical BRAN embedding, NHANES 1999 to 2004, with 95% CIs, before and after adding", "19", C, S_LAB19),
    R("PCA-64, reduced to 64 principal components", "64", H, js(AG03, "layout/pca_dims", fn=lambda v: 64 if 64 in v else None)),
    R("with the INSPIRE paired differences adjusted for two comparisons", "two", C,
      code("research/bran_inspire_adaptation_v1.py", r'"multiplicity_comparisons": (\d+)')),
] + [
    R("ability to work with missing data by removing", r, H, S_RATE[r]) for r in ("25%", "50%", "75%")
] + [
    R("and the other five measurements had the same level of error", "five", C,
      comp("aggregate", AG_EYE, "count of the nine blood count values whose paired MAE difference with minus without "
           "the retina (cohort with retina) has a 95% interval including zero", _cbc_eye_ties)),
]

# 7o. Rules for the V3.26 trims. Reworded sentences are mapped to their V3.25 wording in
# sentence_aliases.json. These rules cover counting words that the new wording prints for the first time. They apply
# from V3.26 on, so the ledgers of earlier versions and their logs are unchanged.
if _MSV and int(_MSV.group(1)) >= 26:
    RULES += [
        R("compared with 0.640 to 0.663 for the four foundation models", "four", C, S_FMS),
        R("all three image models scored above", "three", C, S_IMG_FMS),
        R("macro AUROC averaged over three missingness patterns (Methods)", "three", C,
          js(AG21, "results/screening/macro/all/primary_three_pattern_average/patterns", fn=len)),
        R("AUROCs for osteoporosis and hearing impairment (0.690 and 0.744) fell below those of age alone", "0.690", E,
          js(AG04["oa"], "auroc_bran_retinal_only")),
        R("AUROCs for osteoporosis and hearing impairment (0.690 and 0.744) fell below those of age alone", "0.744", E,
          js(AG04["ear"], "auroc_bran_retinal_only")),
        R("at the same level as the combined embedding (combined minus clinical-only", "-0.001", E,
          csv_(ED1S, "combined_minus_this", {"arm_key": "bran_clinical_state"})),
        R("at the same level as the combined embedding (combined minus clinical-only", "-0.008", IB,
          csv_(ED1S, "diff_ci_low", {"arm_key": "bran_clinical_state"})),
        R("at the same level as the combined embedding (combined minus clinical-only", "0.007", IB,
          csv_(ED1S, "diff_ci_high", {"arm_key": "bran_clinical_state"})),
    ]

# 7p. Rules for V3.31 (18 December 2026). The sentence that defines the disclosure rule is new, and both of its numbers
# are the count floor of the low-hemoglobin kernel. Reworded sentences are mapped to their V3.30 wording in
# sentence_aliases.json. The rules apply from V3.31 on, so earlier ledgers and their logs are unchanged.
if _MSV and int(_MSV.group(1)) >= 31:
    _F4K = "analysis/low_hb_clinical_use/BRAN_NATMED_PUSH_2026-10-02/fig4_low_hb_clinical_use/f4_kernel.py"
    RULES += [
        R("rounded down to a multiple of 20", "20", H, code(_F4K, r"\nFLOOR = (\d+)\n")),
        R("withheld results resting on fewer than 20 people", "20", H, code(_F4K, r"\nFLOOR = (\d+)\n")),
    ]

# 8. Matching, formatting, comparison

def fmt(value, printed):
    d = decimals_of(printed)
    q = Decimal(1).scaleb(-d)
    v = value.quantize(q, rounding=ROUND_HALF_UP)
    if v == 0:
        v = abs(v)
    s = f"{v:,f}" if "," in printed else f"{v:f}"
    if printed.endswith("%"):
        s += "%"
    return v, s


def resolve(src):
    if src.get is None:
        return None, None
    raw = src.get()
    if raw is None:
        raise ValueError(f"source returned no value: {src.path} {src.key}")
    if isinstance(raw, str) and not re.fullmatch(r"[-+]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?", raw.strip()):
        return raw, raw
    raw_d = D(raw)
    val = src.tf[1](raw_d) if src.tf else raw_d
    return raw_d, val


def main():
    rows = []
    all_rules = RULES + GLOBAL
    for sec, para in read_manuscript():
        for sent in split_sentences(para):
            toks = extract_numbers(sent)
            seen = {}
            for t in toks:
                p = norm(t["printed"])
                seen[p] = seen.get(p, 0) + 1
                occ = seen[p]
                cands = [r for r in RULES if r.anchor and has_anchor(r.anchor, sent) and norm(r.printed) == p
                         and (r.occ is None or r.occ == occ)]
                if not cands:
                    cands = [r for r in GLOBAL if norm(r.printed) == p
                             and (r.ctx is None or any(re.search(r.ctx, w) for w in all_wordings(sent)))]
                rule = cands[0] if cands else None
                row = dict(section=sec, sentence=sent, printed_value=t["printed"], kind="", source_type="unsourced",
                           source_path="", source_key="", source_value="", formatted_value="", match="not_applicable",
                           note="", _ident=None, _claim=None)
                if rule is None:
                    row["kind"] = {"version": O, "approval number": O, "license version": O, "fold index": O}.get(t["kind_hint"], "")
                    row["note"] = "no rule matched this number"
                    rows.append(row)
                    continue
                rule.used += 1
                src = rule.src
                row.update(kind=rule.kind, source_type=src.stype, source_path=src.path,
                           source_key=src.key + (f" [{src.tf[0]}]" if src.tf else ""), _ident=src.ident(), _claim=rule.claim)
                notes = [src.note] if src.note else []
                try:
                    raw, val = resolve(src)
                except Exception as exc:  # report, never guess
                    row["note"] = f"source could not be read: {exc}"
                    row["match"] = "no"
                    rows.append(row)
                    continue
                if val is None:
                    row["note"] = "; ".join(notes)
                    rows.append(row)
                    continue
                if isinstance(val, str):
                    row["source_value"] = raw
                    row["formatted_value"] = val
                    row["match"] = "yes" if val == t["printed"] else "no"
                else:
                    pv = numeric_value(t["printed"])
                    dec = decimals_of(t["printed"])
                    if t["word"] or t["kind_hint"] == "fold index":
                        v, s = val, f"{val.normalize():f}"
                    else:
                        v, s = fmt(val, t["printed"])
                    row["source_value"] = f"{raw:f}" if isinstance(raw, Decimal) else str(raw)
                    row["formatted_value"] = s
                    row["match"] = "yes" if pv is not None and v == pv else "no"
                    if dec != 3 and not t["word"]:
                        notes.append(f"text precision {dec} decimals, compared at that precision")
                    if isinstance(raw, Decimal) and not t["word"] and src.tf is None:
                        stored = -raw.normalize().as_tuple().exponent
                        if stored == dec + 1 and raw.normalize().as_tuple().digits[-1] == 5:
                            notes.append(f"DOUBLE ROUNDING: source is stored at {stored} decimals and ends in 5, "
                                         f"so the unrounded value may round the other way")
                    if src.verify is not None:
                        try:
                            _, vv = resolve(src.verify)
                            v2, s2 = fmt(vv, t["printed"])
                            notes.append(("verified against " if v2 == v else "DIFFERS from ") + f"{src.verify.path} "
                                         f"{src.verify.key} ({s2})")
                        except Exception as exc:
                            notes.append(f"verification source could not be read: {exc}")
                row["note"] = "; ".join(n for n in notes if n)
                rows.append(row)
            # Claims printed as a quantifier word, from V3.6 (WORD_CLAIMS). One row per claim, after the numbers of the sentence.
            for wc in WORD_CLAIMS:
                if not (has_anchor(wc.anchor, sent) and re.search(rf"\b{re.escape(wc.word)}\b", sent)):
                    continue
                wc.used += 1
                row = dict(section=sec, sentence=sent, printed_value=wc.word, kind=wc.kind, source_type=wc.stype,
                           source_path=wc.path, source_key=wc.key, source_value="", formatted_value="", match="no",
                           note="", _ident=None, _claim=None)
                try:
                    n_ok, n_all, wnote = wc.src()
                except Exception as exc:  # report, never guess
                    row["note"] = f"source could not be read: {exc}"
                    rows.append(row)
                    continue
                row["source_value"] = f"{n_ok} of {n_all}"
                row["formatted_value"] = wc.word if n_ok == n_all and n_all > 0 else f"{n_ok} of {n_all}"
                row["match"] = "yes" if n_ok == n_all and n_all > 0 else "no"
                row["note"] = "claim printed as a word, all items must satisfy it; " + wnote
                rows.append(row)

    # Disagreements between appearances of the same quantity.
    groups = {}
    for i, r in enumerate(rows):
        for gkey in ([("src",) + r["_ident"] + (r["source_value"],)] if r["_ident"] and r["source_value"] != "" else []) + \
                    ([("claim", r["_claim"])] if r["_claim"] else []):
            groups.setdefault(gkey, []).append(i)
    disagreements = []
    for gkey, idx in groups.items():
        if len(idx) < 2:
            continue
        vals = [numeric_value(rows[i]["printed_value"]) for i in idx]
        if any(v is None for v in vals):
            continue
        d = min(decimals_of(rows[i]["printed_value"]) for i in idx)
        q = Decimal(1).scaleb(-d)
        rounded = {abs(v).quantize(q, rounding=ROUND_HALF_UP) if gkey[0] == "claim" else v.quantize(q, rounding=ROUND_HALF_UP)
                   for v in vals}
        matches = {rows[i]["match"] for i in idx}
        if len(rounded) > 1 or ("yes" in matches and "no" in matches):
            disagreements.append((gkey, idx))
            for i in idx:
                rows[i]["note"] = (rows[i]["note"] + "; " if rows[i]["note"] else "") + \
                    "appears elsewhere with a different printed value or match result"

    # Printed differences that do not equal the difference of the printed components.
    arith, arith_skipped = [], []
    sents = [(r["sentence"], r["printed_value"]) for r in rows]
    for label, a, b, dd in ARITH:
        def find(anchor, val):
            vals = {norm(v) for v in ((val,) if isinstance(val, str) else val)}
            for sent, pv in sents:
                if has_anchor(anchor, sent) and norm(pv) in vals:
                    return numeric_value(pv), sent, pv
            raise ValueError(f"arithmetic check could not find {val} in a sentence containing {anchor!r}")
        try:
            (va, _, _), (vb, _, _), (vd, sd, pd) = find(*a), find(*b), find(*dd)
        except ValueError as exc:
            arith_skipped.append((label, str(exc)))
            continue
        if va - vb != vd:
            if ROUNDING_IN_METHODS:
                label = label.replace(" (text says computed before rounding)", "")
                tag = " (Methods state that differences were computed before rounding)"
            else:
                tag = "" if ("before rounding" not in sd or "before rounding" in label) else " (text says computed before rounding)"
            arith.append((label + tag, a[1], b[1], pd, va - vb))

    cols = ["section", "sentence", "printed_value", "kind", "source_type", "source_path", "source_key",
            "source_value", "formatted_value", "match", "note"]
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # Console summary
    from collections import Counter
    print(f"wrote {OUT} with {len(rows)} rows")
    print("match:", dict(Counter(r["match"] for r in rows)))
    print("source_type:", dict(Counter(r["source_type"] for r in rows)))
    unused = [r for r in RULES if r.used == 0]
    if unused:
        print(f"\n{len(unused)} rules never matched:")
        for r in unused:
            print("  ", (r.anchor if isinstance(r.anchor, str) else r.anchor[-1])[:70], "|", r.printed)
    used_claims = [wc for wc in WORD_CLAIMS if wc.used]
    if used_claims:
        print(f"\nRelease commit read with git: {REL_COMMIT}")
        print("\nCLAIMS PRINTED AS WORDS")
        for r in rows:
            if any(r["printed_value"] == wc.word and has_anchor(wc.anchor, r["sentence"]) for wc in used_claims):
                print(f"  [{r['section']}] {r['printed_value']} :: {r['source_value']} :: match {r['match']} :: {r['sentence'][:100]}")
    print("\nROWS WITH match = no")
    for r in rows:
        if r["match"] == "no":
            print(f"  [{r['section']}] printed {r['printed_value']} source {r['formatted_value']} "
                  f"({r['source_path']} :: {r['source_key']}) {r['note']}")
    print("\nUNSOURCED")
    for r in rows:
        if r["source_type"] == "unsourced":
            print(f"  [{r['section']}] {r['printed_value']} :: {r['note']} :: {r['sentence'][:120]}")
    print("\nDOUBLE ROUNDING RISKS")
    for r in rows:
        if "DOUBLE ROUNDING" in r["note"]:
            print(f"  [{r['section']}] printed {r['printed_value']} from stored {r['source_value']} ({r['source_path']} :: {r['source_key']})")
    print("\nPRINTED DIFFERENCE NOT EQUAL TO THE DIFFERENCE OF PRINTED COMPONENTS")
    for label, a, b, d, got in arith:
        print(f"  {label}: {a} minus {b} gives {got}, text prints {d}")
    if AUTHOR_TYPE != "external_reference":
        n_flag = sum(1 for x in arith if "before rounding" not in x[0])
        if ROUNDING_IN_METHODS:
            print(f"  {len(arith)} differ, all covered by the Methods sentence '{ROUNDING_SENTENCE}', {n_flag} without it")
        else:
            print(f"  {len(arith)} differ, {len(arith) - n_flag} in sentences that say computed before rounding, {n_flag} without that statement")
        if arith_skipped:
            print(f"  {len(arith_skipped)} arithmetic checks name numbers this manuscript does not print and were skipped")
    print("\nDISAGREEMENTS")
    for gkey, idx in disagreements:
        print("  ", gkey, [(rows[i]["section"], rows[i]["printed_value"], rows[i]["match"]) for i in idx])


if __name__ == "__main__":
    main()
