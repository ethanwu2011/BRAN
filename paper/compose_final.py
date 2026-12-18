"""Compose the manuscript figure set from the panel builds.

The final set merges the missing-field figure with the foundation-model figure and moves the condition-family
comparison (old Fig. 4c) to Extended Data. The panel builds (Figure_1 to Figure_6 and Extended_Data_Figure_1 to 4 in
this folder, made by rebuild_all.sh) are not changed. This script copies their shapes, charts and chart workbooks into
the final set in final/ without redrawing anything. The final figures are made as follows.

  final Figure 1                = Figure_1 (its panel d already names the new numbers)
  final Figure 2                = Figure_2
  final Figure 3                = Figure_3 (a, b) with Figure_4 panels a and b below it, relettered c and d
  final Figure 4                = Figure_5
  final Figure 5                = Figure_6
  final Extended Data Figure 1  = Extended_Data_Figure_1 (a, b) with Figure_4 panel c below it as panel c
  final Extended Data Figure 2 to 4 = Extended_Data_Figure_2 to 4

Copied shapes keep their size and horizontal position and move down by a fixed amount. Every copied part gets a new
name and every copied shape a new id. The script checks that each copied chart's XML and workbook are byte-identical
to the source, that every shape moved by exactly the stated amount, and that the shape counts add up.

Run with  python compose_final.py   (after zsh rebuild_all.sh)
"""
import copy
import hashlib
import shutil
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.util import Emu, Mm

import bran_pptx as B
from combine_figures_deck import clone_part, R_NS, SKIP

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
HERE = bran_paper_config.FIGURE_OUT  # repo patch, see paper/sync_patch.py
OUT = HERE / 'final'
P_NS = 'http://schemas.openxmlformats.org/presentationml/2006/main'
A_NS = 'http://schemas.openxmlformats.org/drawingml/2006/main'


def mm(e):
    return Emu(e).mm


def append_shapes(base, src_path, keep, dy_mm, prefix, reletter):
    """Copy the shapes of src_path's slide for which keep(shape) is true into base's slide, moved down by dy_mm."""
    src = Presentation(src_path)
    s = src.slides[0]
    d = base.slides[0]
    package = base.part.package
    done, rid_map = {}, {}
    for rId, rel in s.part.rels.items():
        if rel.reltype in SKIP:
            continue
        if rel.is_external:
            rid_map[rId] = d.part.rels.get_or_add_ext_rel(rel.reltype, rel.target_ref)
        else:
            rid_map[rId] = d.part.relate_to(clone_part(rel.target_part, package, prefix, done), rel.reltype)
    id_base = 1 + max(int(e.get('id')) for e in d.shapes._spTree.iter('{%s}cNvPr' % P_NS))
    id_off = id_base + 1000
    tree = d.shapes._spTree
    dy = int(Mm(dy_mm))
    copied = []
    for shp in s.shapes:
        if not keep(shp):
            continue
        el = copy.deepcopy(shp._element)
        for node in el.iter():
            for attr in list(node.attrib):
                if attr.startswith('{%s}' % R_NS):
                    node.attrib[attr] = rid_map[node.attrib[attr]]
            if node.tag == '{%s}cNvPr' % P_NS:
                node.set('id', str(int(node.get('id')) + id_off))
            if node.tag in ('{%s}stCxn' % A_NS, '{%s}endCxn' % A_NS):
                node.set('id', str(int(node.get('id')) + id_off))
        off = el.find('.//{%s}off' % A_NS)
        assert off is not None, shp.name
        off.set('y', str(int(off.get('y')) + dy))
        tree.append(el)
        copied.append((shp, el))
    # Reletter the panel letters.
    n_letters = 0
    for shp, el in copied:
        if shp.has_text_frame and shp.text_frame.text.strip() in reletter:
            ts = el.findall('.//{%s}t' % A_NS)
            assert len(ts) == 1, shp.name
            ts[0].text = reletter[shp.text_frame.text.strip()]
            n_letters += 1
    assert n_letters == len(reletter), (src_path.name, n_letters)
    return src, copied, dy


def verify(final_path, base_src, extra_src, keep, dy):
    """Shapes of the base appear unchanged, kept shapes of the extra source appear moved by dy, charts identical."""
    f = Presentation(final_path).slides[0].shapes
    b = list(Presentation(base_src).slides[0].shapes)
    e = [s for s in Presentation(extra_src).slides[0].shapes if keep(s)]
    assert len(f) == len(b) + len(e), (final_path.name, len(f), len(b), len(e))
    for x, y in zip(b, list(f)[:len(b)]):
        assert (x.left, x.top, x.width, x.height, x.shape_type) == (y.left, y.top, y.width, y.height, y.shape_type)
    for x, y in zip(e, list(f)[len(b):]):
        assert (x.left, x.top + dy, x.width, x.height, x.shape_type) == (y.left, y.top, y.width, y.height, y.shape_type), x.name
        if x.has_chart:
            assert etree.tostring(x.chart._chartSpace) == etree.tostring(y.chart._chartSpace), x.name
            assert x.chart.part.chart_workbook.xlsx_part.blob == y.chart.part.chart_workbook.xlsx_part.blob, x.name
        if x.has_text_frame and x.text_frame.text.strip() not in ('a', 'b', 'c'):
            assert x.text_frame.text == y.text_frame.text, x.name
    return len(b), len(e)


def compose(base_name, extra_name, keep, dy_mm, height_mm, prefix, reletter, out_name):
    dst = OUT / f'{out_name}.pptx'
    base = Presentation(HERE / f'{base_name}.pptx')
    src, copied, dy = append_shapes(base, HERE / f'{extra_name}.pptx', keep, dy_mm, prefix, reletter)
    bottom = max(mm(s.top + s.height) for s, _ in copied) + dy_mm
    assert bottom <= height_mm, (out_name, bottom, height_mm)
    base.slide_height = Mm(height_mm)
    base.save(dst)
    B.normalize_pptx(dst)
    nb, ne = verify(dst, HERE / f'{base_name}.pptx', HERE / f'{extra_name}.pptx', keep, dy)
    if bran_paper_config.render_enabled():  # repo patch, see paper/sync_patch.py
        B.render_pptx(dst)  # repo patch, see paper/sync_patch.py
    print(f'{out_name}: {nb} shapes from {base_name} and {ne} from {extra_name}, moved down {dy_mm} mm, {height_mm} mm tall')


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    for src, dst in [('Figure_1', 'Figure_1'), ('Figure_2', 'Figure_2'), ('Figure_5', 'Figure_4'), ('Figure_6', 'Figure_5'),
                     ('Extended_Data_Figure_2', 'Extended_Data_Figure_2'), ('Extended_Data_Figure_3', 'Extended_Data_Figure_3'),
                     ('Extended_Data_Figure_4', 'Extended_Data_Figure_4')]:
        for ext in ('pptx', 'pdf', 'png') if bran_paper_config.render_enabled() else ('pptx',):  # repo patch, see paper/sync_patch.py
            shutil.copy2(HERE / f'{src}.{ext}', OUT / f'{dst}.{ext}')
    ab = lambda s: mm(s.top) < 43.75     # old Fig. 4 panels a and b end at 43.5 mm, panel c starts at 44.0 mm
    c = lambda s: mm(s.top) >= 43.75
    compose('Figure_3', 'Figure_4', ab, 61.0, 105.0, 'f4ab', {'a': 'c', 'b': 'd'}, 'Figure_3')
    compose('Extended_Data_Figure_1', 'Figure_4', c, 47.0, 133.0, 'f4c', {'c': 'c'}, 'Extended_Data_Figure_1')
    sums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('*.pptx'))}
    (OUT / 'SHA256_pptx.txt').write_text(''.join(f'{v}  {k}\n' for k, v in sums.items()))
    (OUT / 'README.md').write_text(
        '# Manuscript figure set\n\n'
        'Made by compose_final.py from the panel builds in the parent folder. Figure 3 is the old Figure 3 with the old '
        'Figure 4 panels a and b below it (now c and d). Extended Data Figure 1 gains the old Figure 4 panel c. The old '
        'Figures 5 and 6 are now Figures 4 and 5. Edit these files for the paper. The panel builds keep the old numbers '
        'because their checks and the code release use them.\n')


if __name__ == '__main__':
    main()
