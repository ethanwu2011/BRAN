"""Check Figure_1.pptx against FACTS.md, the Fig. 1a Source Data and the figure rules.

Reopens the slide and reads every shape back. FACTS.md is parsed here on its
own, without importing the build script, so the two cannot share a mistake.
The training counts printed in panel a, and the counts typed in FACTS.md, must
equal source_data/fig1a_training_sources.csv, which
extract/extract_fig1a_training_sources.py writes from the E4 aggregate.
Prints one line per check and ends with FAILURES n.
"""
import csv
import hashlib
import itertools
import math
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
PPTX = bran_paper_config.FIGURE_OUT / "Figure_1.pptx"
FACTS = bran_paper_config.FIGURE_1_FACTS
SRC_CSV = bran_paper_config.SOURCE_DATA / "fig1a_training_sources.csv"
MM = 36000
EYE, BLOOD, SHARED, GRAY, MIDGRAY, INK, WHITE = "0072B2", "E41A1C", "222222", "B0B0B0", "7F7F7F", "000000", "FFFFFF"
PALETTE = {EYE, BLOOD, SHARED, GRAY, MIDGRAY, INK, WHITE}
WORDS = {"three": "3", "five": "5", "nine": "9"}

bad = 0


def check(ok, msg):
    global bad
    bad += not ok
    print(("ok   " if ok else "FAIL ") + msg)


# FACTS.md
facts = FACTS.read_text()
rows = []
for m in re.finditer(r"^\| (Retina only|Retina and clinical, paired|Clinical only) \| ([^|]+?) \| ([^|]+?) \|$",
                     facts, re.M):
    kind, src, cnt = m.groups()
    rows.append((kind, src.strip(), [(int(n.replace(",", "")), u)
                                     for n, u in re.findall(r"at least ([\d,]+) (people|photographs)", cnt)]))
check(len(rows) == 7, f"FACTS.md lists {len(rows)} training sources")
facts_digits = facts
for w, d in WORDS.items():
    facts_digits = re.sub(rf"\b{w}\b", d, facts_digits, flags=re.I)
FACT_NUMS = {n.replace(",", "") for n in re.findall(r"\d[\d,]*", facts_digits)}
FACT_NUMS.add(str(sum(1 for r in rows if r[0] == "Clinical only")))   # "5 sources"


def fact(pattern):
    m = re.search(pattern, facts_digits)
    assert m, pattern
    return m.group(1)


N_FEAT = fact(r"becomes (\d+) features")
N_VAL = fact(r"Clinical measurements\. (\d+) values")
N_STATE = int(fact(r"The state has (\d+) dimensions"))
N_BLOCKS = int(fact(r"in (\d+) blocks of"))
N_BLOCK = int(fact(r"blocks of (\d+)"))
N_COND = fact(r"probabilities for (\d+) conditions")
N_CBC = int(fact(r"estimates of (\d+) blood count values"))
CBC_NAMES = [s.strip() for s in fact(r"blood count values \(([^)]+)\)").split(",")]
COHORTS = re.findall(r"([A-Za-z]+) \(", fact(r"without retinal images, (.+)\.\n"))
AGE_TYPES = fact(r"typed age \(([^)]+)\)").replace(" or ", ", ").split(", ")
ENCODER = fact(r"features from a (\S+) vision transformer")
check(N_BLOCKS * N_BLOCK == N_STATE, f"FACTS.md state {N_STATE} = {N_BLOCKS} blocks of {N_BLOCK}")

# Slide
prs = Presentation(PPTX)
W, H = prs.slide_width, prs.slide_height
check(W == 180 * MM, f"slide width {W / MM:.1f} mm")
check(H <= 170 * MM, f"slide height {H / MM:.1f} mm, at most 170")
slide = prs.slides[0]


def walk(shapes, parent=None):
    for s in shapes:
        yield s, parent
        if s.shape_type == 6:      # group
            yield from walk(s.shapes, s)


ALL = list(walk(slide.shapes))
by_name = {}
for s, _ in ALL:
    by_name.setdefault(s.name, []).append(s)


def one(name):
    got = by_name.get(name, [])
    if len(got) != 1:
        check(False, f"exactly one shape named {name!r} (found {len(got)})")
        return None
    return got[0]


def lines(shape):
    return [p.text for p in shape.text_frame.paragraphs] if shape is not None and shape.has_text_frame else []


def text(shape):
    return " ".join(lines(shape))


def fill_of(shape):
    sp = shape._element.find(qn("p:spPr"))
    sf = sp.find(qn("a:solidFill")) if sp is not None else None
    if sf is not None:
        return sf.find(qn("a:srgbClr")).get("val")
    if sp is not None and sp.find(qn("a:pattFill")) is not None:
        return "pattern"
    return None


def line_of(shape):
    sp = shape._element.find(qn("p:spPr"))
    ln = sp.find(qn("a:ln")) if sp is not None else None
    if ln is None or ln.find(qn("a:noFill")) is not None:
        return None
    sf = ln.find(qn("a:solidFill"))
    return sf.find(qn("a:srgbClr")).get("val") if sf is not None else None


def geom(shape):
    g = shape._element.find(".//" + qn("a:prstGeom"))
    return g.get("prst") if g is not None else None


# Panel a. Printed counts and circle areas
KIND_COLOR = {"Retina only": EYE, "Retina and clinical, paired": SHARED, "Clinical only": BLOOD}
ratios = []
for kind, src, counts in rows:
    want = [src] + [f"≥{n:,} {u}" for n, u in counts]
    got = lines(one(f"Source {src}"))
    check(got == want, f"a {src} prints {' | '.join(got)}")
    c = one(f"Circle {src}")
    if c is not None:
        check(geom(c) == "ellipse" and abs(c.width - c.height) <= 2, f"a {src} is a native circle")
        check(fill_of(c) == KIND_COLOR[kind], f"a {src} circle colored {fill_of(c)} for {kind}")
        ratios.append((src, (c.width / MM) ** 2 / counts[0][0]))
r0 = ratios[0][1]
check(all(abs(r / r0 - 1) < 1e-3 for _, r in ratios),
      "a circle areas proportional to people counts (max relative deviation "
      f"{max(abs(r / r0 - 1) for _, r in ratios):.1e})")
for kind, lab, col in [("Retina only", "Retinal only", EYE), ("Retina and clinical, paired", "Paired", SHARED),
                       ("Clinical only", "Clinical only", BLOOD)]:
    k = one(f"Kind {lab}")
    if k is not None:
        rpr = k._element.find(".//" + qn("a:rPr"))
        clr = rpr.find(".//" + qn("a:srgbClr")).get("val")
        check(text(k) == lab and clr == col, f"a kind label {lab} in {clr}")

# Panel a against the Source Data CSV
# One CSV row per printed count, in figure order. Kinds, sources, counts and
# units must equal both FACTS.md and the slide, and the CSV must name an
# aggregate whose bytes still have the SHA-256 it records.
src_rows = sorted(csv.DictReader(open(SRC_CSV, newline="")), key=lambda r: int(r["row_order"]))
csv_sources = {}
for r in src_rows:
    csv_sources.setdefault((r["kind"], r["source"]), []).append((int(r["count_at_least"]), r["unit"]))
check([(kind, src) for kind, src, _ in rows] == list(csv_sources),
      f"a FACTS.md sources and kinds equal fig1a_training_sources.csv in order ({len(csv_sources)} sources)")
for kind, src, counts in rows:
    from_csv = csv_sources.get((kind, src), [])
    check(counts == from_csv, f"a {src} FACTS.md counts {counts} equal the CSV {from_csv}")
    want = [src] + [f"≥{n:,} {u}" for n, u in from_csv]
    got = lines(one(f"Source {src}"))
    check(got == want, f"a {src} printed counts {' | '.join(got[1:])} equal fig1a_training_sources.csv")
for f, s in sorted({(r["source_file"], r["source_sha256"]) for r in src_rows}):
    p = bran_paper_config.aggregate_file(f)  # repo patch, see paper/sync_patch.py
    if p is not None:  # repo patch, see paper/sync_patch.py
        check(p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == s,  # repo patch, see paper/sync_patch.py
              f"a CSV source {f} has the SHA-256 the CSV records")  # repo patch, see paper/sync_patch.py
    else:  # repo patch, see paper/sync_patch.py
        check(bran_paper_config.sync_verified_sha256(f) == s,  # repo patch, see paper/sync_patch.py
              f"a CSV source {f} has the SHA-256 the CSV records, as verified against the "  # repo patch, see paper/sync_patch.py
              "restricted aggregate at sync (aggregate not distributed, BRAN_WORKSPACE unset)")  # repo patch, see paper/sync_patch.py
CSV_COUNTS = {c for counts in csv_sources.values() for c in counts}

# Every number printed anywhere is a FACTS number
alltext = []
for s, _ in ALL:
    if s.has_text_frame and text(s).strip():
        alltext.append((s.name, text(s)))
for name, t in alltext:
    for m in re.finditer(r"≥([\d,]+) (people|photographs)", t):
        n = int(m.group(1).replace(",", ""))
        ok = any((n, m.group(2)) in counts for _, _, counts in rows)
        check(ok, f"printed lower bound {m.group(0)} is in FACTS.md")
        check((n, m.group(2)) in CSV_COUNTS, f"printed lower bound {m.group(0)} is in fig1a_training_sources.csv")
stray = []
for name, t in alltext:
    t2 = re.sub(r"(Extended Data )?Fig\. \d+", "", t).replace(ENCODER, "")
    for n in re.findall(r"\d[\d,]*", t2):
        if n.replace(",", "") not in FACT_NUMS:
            stray.append((name, n))
check(not stray, f"every printed number appears in FACTS.md {stray if stray else ''}")
check(ENCODER in " ".join(t for _, t in alltext), f"image encoder printed as {ENCODER}")
for want, where in [(f"{N_FEAT} features", "Retinal features count"), (f"{N_FEAT} features", "Panel c features count"),
                    (f"{N_VAL} values with masks", "Clinical values count"),
                    (f"{N_VAL} values with masks", "Panel c values count"),
                    (f"{N_STATE}-dimensional state", "State title"),
                    (f"{N_STATE}-dimensional state", "State column title"),
                    (f"{N_COND} condition logits", f"Output {N_COND} condition logits"),
                    (f"{N_CBC} blood count values", f"Output {N_CBC} blood count values"),
                    (f"{N_COND} conditions", f"Use {N_COND} conditions")]:
    check(text(one(where)) == want, f"{where} reads {want!r}")
for lab in ["retinal-associated", "shared", "clinical-associated"]:
    check(text(one(f"Block size {lab}")) == f"{N_BLOCK} {lab}", f"b block label {N_BLOCK} {lab}")
srcc = {"Source Retinal only": ["Retinal only", "BRSET"], "Source Paired": ["Paired", "AI-READI"],
        "Source Clinical only": ["Clinical only", f"{sum(1 for r in rows if r[0] == 'Clinical only')} sources"]}
for nm, want in srcc.items():
    check(lines(one(nm)) == want, f"c {nm} reads {' | '.join(want)}")

# The state
BLOCK_COL = [EYE, SHARED, BLOOD]


def state_cells(name):
    g = one(name)
    if g is None:
        return []
    cells = list(g.shapes)
    # Sort by cell center on a 0.1 mm grid, so outlined cells, which are
    # inset by half their line width, sort with the filled cells of their row.
    return sorted(cells, key=lambda c: (round((c.top + c.height / 2) / 3600), c.left + c.width / 2))


for name, prior in [(f"BRAN state, {N_STATE} cells", None), ("Example state retinal only", 2),
                    ("Example state clinical only", 0), ("Example state both", None), ("Panel d state", None)]:
    cells = state_cells(name)
    check(len(cells) == N_STATE, f"{name} has {len(cells)} cells")
    split = []
    ok = True
    for b in range(N_BLOCKS):
        blk = cells[b * N_BLOCK:(b + 1) * N_BLOCK]
        n_col = 0
        for c in blk:
            if b == prior:
                ok &= fill_of(c) is None and line_of(c) == BLOCK_COL[b]
                n_col += line_of(c) == BLOCK_COL[b]
            else:
                ok &= fill_of(c) == BLOCK_COL[b] and line_of(c) is None
                n_col += fill_of(c) == BLOCK_COL[b]
        split.append(n_col)
    check(ok and split == [N_BLOCK] * N_BLOCKS,
          f"{name} top to bottom {split} blue, near-black, vermillion"
          + ("" if prior is None else f", block {prior + 1} outlined as the learned prior"))
col = state_cells("State column")
cs = [fill_of(c) for c in col]
k = len(cs) // N_BLOCKS
check(len(cs) % N_BLOCKS == 0 and cs == [EYE] * k + [SHARED] * k + [BLOOD] * k,
      f"c state column {k}, {k}, {k} cells blue, near-black, vermillion")

# Geometry rules
ROUNDED = {"flowChartAlternateProcess", "flowChartTerminator", "plaque", "can", "donut", "flowChartConnector"}
ELLIPSE_OK = ("Circle ", "Route split", "Branch ", "Dot ", "Age reported point")
rounded, stray_ellipse, custom = [], [], []
for s, _ in ALL:
    g = geom(s)
    if s._element.find(".//" + qn("a:custGeom")) is not None:
        custom.append(s.name)
    if g is None:
        continue
    if "round" in g.lower() or g in ROUNDED:
        rounded.append((s.name, g))
    if g == "ellipse" and not s.name.startswith(ELLIPSE_OK):
        stray_ellipse.append(s.name)
check(not rounded, f"no rounded geometry {rounded if rounded else ''}")
check(not stray_ellipse, f"ellipses only for circles, dots and route points {stray_ellipse if stray_ellipse else ''}")
check(not custom, f"no freeform shapes {custom if custom else ''}")
shadows = [s.name for s, _ in ALL if s._element.find(".//" + qn("a:outerShdw")) is not None]
check(not shadows, "no shadows")
grads = [s.name for s, _ in ALL if s._element.find(".//" + qn("a:gradFill")) is not None]
check(not grads, "no gradients")

# Colors and fonts
xml = slide._element.xml
used = set(re.findall(r'srgbClr val="([0-9A-Fa-f]{6})"', xml))
check(used <= PALETTE, f"slide colors within the palette {sorted(used - PALETTE) if used - PALETTE else ''}")
svg_cols = set()
for rel in slide.part.rels.values():
    if rel.reltype.endswith("/image") and rel.target_part.content_type == "image/svg+xml":
        svg_cols |= set(c.upper() for c in re.findall(r'fill="#([0-9A-Fa-f]{6})"', rel.target_part.blob.decode()))
check(svg_cols <= PALETTE, f"icon colors within the palette {sorted(svg_cols)}")
fonts, sizes, wraps = set(), set(), []
for s, _ in ALL:
    if not s.has_text_frame:
        continue
    bp = s._element.find(".//" + qn("a:bodyPr"))
    if text(s).strip() and bp is not None and bp.get("wrap") != "none":
        wraps.append(s.name)
    for p in s.text_frame.paragraphs:
        for r in p.runs:
            if r.text:
                fonts.add(r.font.name)
                sizes.add(r.font.size.pt if r.font.size else None)
check(fonts == {"Arial"}, f"fonts {fonts}")
check(sizes <= {6.0, 7.0, 8.0}, f"font sizes {sorted(sizes)}")
check(not wraps, f"no text box wraps {wraps if wraps else ''}")

# Everything on the slide
off = []
for s, parent in ALL:
    if parent is not None:
        continue
    if s.left < -1 or s.top < -1 or s.left + s.width > W + 1 or s.top + s.height > H + 1:
        off.append(s.name)
check(not off, f"all shapes inside the slide {off if off else ''}")

# Text boxes must not overlap each other or labeled boxes.
boxes = []
for s, parent in ALL:
    if parent is None and s.has_text_frame and text(s).strip():
        boxes.append((s.name, s.left / MM, s.top / MM, (s.left + s.width) / MM, (s.top + s.height) / MM))
clash = []
for a, b in itertools.combinations(boxes, 2):
    ix = min(a[3], b[3]) - max(a[1], b[1])
    iy = min(a[4], b[4]) - max(a[2], b[2])
    if ix > 0.05 and iy > 0.05:
        clash.append((a[0], b[0]))
check(not clash, f"no overlapping text {clash if clash else ''}")

# Panel b and c content
AGE_SHOWN = ["reported", "unknown"]   # two types are drawn, the Methods describe all of them
check(set(AGE_SHOWN) <= set(AGE_TYPES), f"b the age types shown are among the facts {AGE_TYPES}")
for t in AGE_SHOWN:
    check(text(one(f"Age label {t}")) == t, f"b typed age glyph labeled {t}")
for t in set(AGE_TYPES) - set(AGE_SHOWN):
    check(not [s for s, _ in ALL if s.name == f"Age label {t}"], f"b no glyph for {t}")
miss = [s.name for s, _ in ALL if s.name.endswith(" missing") and not text(s).strip() and fill_of(s) != "pattern"]
check(not miss, "missing values drawn with the pattern fill")
check(any(fill_of(s) == "pattern" for s, _ in ALL if s.name.startswith(("Other clinical", "Blood count"))),
      "b clinical rows include hatched missing values")
check("learned prior" in text(one("Key learned prior label")), "b key explains the learned prior")
ids = {s.shape_id: s.name for s, _ in ALL}


def ends(c):
    """Names of the shapes a connector is glued to, at its start and end."""
    st = c._element.find(".//" + qn("a:stCxn"))
    en = c._element.find(".//" + qn("a:endCxn"))
    return (ids.get(int(st.get("id"))) if st is not None else None,
            ids.get(int(en.get("id"))) if en is not None else None)


CONNECTORS = [s for s, _ in ALL if s._element.tag.endswith("cxnSp")]
age_c = [c for c in CONNECTORS if c.name == "Typed age to clinical encoder"]
check(len(age_c) == 1 and ends(age_c[0]) == ("Typed age", "Clinical encoder"),
      "c typed age is glued to the clinical encoder")
age_targets = {ends(c)[1] for c in CONNECTORS if ends(c)[0] == "Typed age"}
check(age_targets == {"Clinical encoder"}, f"c typed age feeds only {age_targets}")
glued = [c.name for c in CONNECTORS if None in ends(c)]
n_cx = len(CONNECTORS)
print(f"info {n_cx - len(glued)} glued connectors, {len(glued)} plain lines")
check("(frozen)" in text(one("Image encoder")) and "Adapted" in text(one("Image encoder")),
      "c image encoder is adapted and frozen")

sup = {"AI-READI": None, "Clinical only": None, "BRSET": None}
m_all = re.search(r"AI-READI supports all of them", facts)
m_cl = re.search(r"Clinical-only sources support ([a-z ]+?)\.", facts).group(1)
m_br = re.search(r"BRSET supports ([a-z ]+?) only", facts).group(1)
OBJ = {"blood counts": "cbc", "clinical values": "values", "retinal features": "features"}
expect = set()
if m_all:
    expect |= {("AI-READI", k) for k in ["conditions", "cbc", "values", "features"]}
expect |= {("Clinical only", OBJ[p.strip()]) for p in m_cl.split(" and ")}
expect |= {("BRSET", OBJ[m_br.strip()])}
got = set()
for s, _ in ALL:
    m = re.match(r"Dot (\w+) (.+)$", s.name)
    if m:
        got.add((m.group(2), m.group(1)))
check(got == expect, f"c training-source table dots match FACTS.md ({len(got)} dots)")

# Panel d. New figure numbers
REFS = {f"{N_COND} conditions": "Fig. 2",
        "Detection as clinical fields go missing": "Fig. 3a,b",
        "Comparison with single-modality foundation models": "Fig. 3c,d",
        "Erased blood count": "Fig. 4",
        "Clinical patterns": "Fig. 5",
        "Three external cohorts without retinal images": "Extended Data Fig. 4"}
for use, ref in REFS.items():
    check(text(one(f"Use {use}")) == use and text(one(f"Ref {use}")) == ref, f"d {use} -> {ref}")
old = [t for _, t in alltext if re.search(r"Figs\.|Fig\. 1\b|Fig\. 7", t)]
check(not old, f"d no old or self figure references {old if old else ''}")
ABBR = {"hemoglobin": "Hb", "hematocrit": "Hct", "red cells": "RBC", "MCV": "MCV", "MCH": "MCH",
        "MCHC": "MCHC", "RDW": "RDW", "white cells": "WBC", "platelets": "Plt"}
chips = sorted([s for s, _ in ALL if s.name.startswith("Chip ")], key=lambda s: s.left)
want = [ABBR[n] for n in CBC_NAMES]
check([text(c) for c in chips] == want and len(chips) == N_CBC, f"d {len(chips)} blood count chips {want}")
check(all(geom(c) == "rect" and fill_of(c) is None and line_of(c) == BLOOD for c in chips),
      "d chips are outlined square vermillion rectangles")
coh = sorted([s for s, _ in ALL if s.name.startswith("Cohort ")], key=lambda s: s.left)
check([text(c) for c in coh] == COHORTS, f"d external cohorts {COHORTS}")

# Icons and legend
pics = [s for s, _ in ALL if s.shape_type == 13]
svg = [s for s in pics if s._element.find(".//{http://schemas.microsoft.com/office/drawing/2016/SVG/main}svgBlip")
       is not None]
# Pictures are Font Awesome SVG icons or BioRender art (blood tube, eye and
# patient chart), whose embedded bytes must equal the cut-out files exactly.
import hashlib as _hl
_BR = bran_paper_config.BIORENDER_DIR  # repo patch, see paper/sync_patch.py
_cut = {"BioRender blood tube": _BR / "anatomy" / "blood_tube.png",
        "BioRender eye": _BR / "anatomy" / "eye.png",
        "BioRender patient chart": _BR / "people" / "patient_chart.png"}
br = [s for s in pics if any(s.name.startswith(k) for k in _cut)]
if not bran_paper_config.biorender_icons():  # repo patch, see paper/sync_patch.py
    check(not br and len(svg) == len(pics), f"no BioRender cut-outs, {len(pics)} icons, all Font Awesome SVG")  # repo patch, see paper/sync_patch.py
    _cut = {}  # repo patch, see paper/sync_patch.py
for k, f in _cut.items():
    got = [s for s in br if s.name.startswith(k)]
    want = _hl.sha256(f.read_bytes()).hexdigest()
    check(len(got) >= 1 and all(_hl.sha256(s.image.blob).hexdigest() == want for s in got),
          f"{len(got)} {k} pictures, bytes identical to the cut-out file")
check(len(svg) + len(br) == len(pics), f"{len(pics)} pictures, {len(svg)} Font Awesome SVG and {len(br)} BioRender")

print("FAILURES", bad)
sys.exit(1 if bad else 0)
