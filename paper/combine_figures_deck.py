"""Combine the single-slide figure files into one editable PowerPoint deck, one figure per slide.

Each slide is a copy of the figure's own slide. Shapes keep their positions, and charts keep their embedded workbooks,
so Edit Data still works. Every part is copied, not shared, and gets a unique name. The deck is 180 mm wide and as tall
as the tallest figure (Extended Data Fig. 3, 166 mm). Shorter figures sit at the top left of their slide with white
space below, so coordinates are unchanged from the single-figure files. By default the deck joins the ten panel
builds. With --final it joins the nine figures that compose_final.py writes to final/.

Run with  python combine_figures_deck.py [--final] [OUT.pptx]
"""
import copy
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI
from pptx.util import Emu

import bran_pptx as B

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
HERE = bran_paper_config.FIGURE_OUT  # repo patch, see paper/sync_patch.py
NAMES = ['Figure_1', 'Figure_2', 'Figure_3', 'Figure_4', 'Figure_5', 'Figure_6',
         'Extended_Data_Figure_1', 'Extended_Data_Figure_2', 'Extended_Data_Figure_3', 'Extended_Data_Figure_4']
SHORT = {'Figure_1': 'f1', 'Figure_2': 'f2', 'Figure_3': 'f3', 'Figure_4': 'f4', 'Figure_5': 'f5', 'Figure_6': 'f6',
         'Extended_Data_Figure_1': 'ed1', 'Extended_Data_Figure_2': 'ed2', 'Extended_Data_Figure_3': 'ed3',
         'Extended_Data_Figure_4': 'ed4'}
FINAL = '--final' in sys.argv
ARGS = [a for a in sys.argv[1:] if a != '--final']
if FINAL:
    # The composed figure set that compose_final.py writes to final/.
    HERE = HERE / 'final'
    NAMES = ['Figure_1', 'Figure_2', 'Figure_3', 'Figure_4', 'Figure_5',
             'Extended_Data_Figure_1', 'Extended_Data_Figure_2', 'Extended_Data_Figure_3', 'Extended_Data_Figure_4']
    SHORT = {n: n.replace('Extended_Data_Figure_', 'ed').replace('Figure_', 'f') for n in NAMES}
OUT = Path(ARGS[0]) if ARGS else HERE / 'BRAN_all_figures_editable.pptx'
R_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
SKIP = {RT.SLIDE_LAYOUT, RT.NOTES_SLIDE}


def clone_part(part, package, prefix, done):
    """Copy a part and, recursively, the parts it relates to, under new unique names."""
    if id(part) in done:
        return done[id(part)]
    folder, name = str(part.partname).rsplit('/', 1)
    new = Part(PackURI(f'{folder}/{prefix}_{name}'), part.content_type, package, part.blob)
    done[id(part)] = new
    for rId, rel in part.rels.items():
        if rel.is_external:
            new_rId = new.rels.get_or_add_ext_rel(rel.reltype, rel.target_ref)
        else:
            new_rId = new.relate_to(clone_part(rel.target_part, package, prefix, done), rel.reltype)
        assert new_rId == rId, (str(part.partname), rId, new_rId)
    return new


def main():
    assert not OUT.exists(), f'{OUT} exists, refusing to overwrite'
    srcs = [Presentation(HERE / f'{n}.pptx') for n in NAMES]
    for s in srcs:
        assert len(s.slides) == 1 and s.slide_width == srcs[0].slide_width
    deck = Presentation(HERE / f'{NAMES[0]}.pptx')
    deck.slide_width = srcs[0].slide_width
    deck.slide_height = max(s.slide_height for s in srcs)
    first = deck.slides[0]
    # Drop the copy of Fig. 1 that came with the base file, then rebuild every slide the same way.
    sldIdLst = deck.slides._sldIdLst
    rId0 = sldIdLst[0].rId
    deck.part.drop_rel(rId0)
    sldIdLst.remove(sldIdLst[0])
    layout = [l for l in deck.slide_layouts if l.name == 'Blank'][0]
    package = deck.part.package
    for name, src in zip(NAMES, srcs):
        s = src.slides[0]
        new = deck.slides.add_slide(layout)
        for shp in list(new.shapes):
            shp._element.getparent().remove(shp._element)
        done = {}
        rid_map = {}
        for rId, rel in s.part.rels.items():
            if rel.reltype in SKIP:
                continue
            if rel.is_external:
                rid_map[rId] = new.part.rels.get_or_add_ext_rel(rel.reltype, rel.target_ref)
                continue
            child = clone_part(rel.target_part, package, SHORT[name], done)
            rid_map[rId] = new.part.relate_to(child, rel.reltype)
        tree = new.shapes._spTree
        for el in s.shapes._spTree.iterchildren():
            if el.tag.endswith('}nvGrpSpPr') or el.tag.endswith('}grpSpPr'):
                continue
            el2 = copy.deepcopy(el)
            for node in el2.iter():
                for attr in list(node.attrib):
                    if attr.startswith('{%s}' % R_NS):
                        v = node.attrib[attr]
                        assert v in rid_map, (name, attr, v)
                        node.attrib[attr] = rid_map[v]
            tree.append(el2)
        new.name = name
    deck.save(OUT)
    B.normalize_pptx(OUT)
    check = Presentation(OUT)
    assert len(check.slides) == len(NAMES)
    for n, src, sl in zip(NAMES, srcs, check.slides):
        a = [(sh.shape_type, sh.left, sh.top, sh.width, sh.height, sh.has_text_frame and sh.text_frame.text) for sh in src.slides[0].shapes]
        b = [(sh.shape_type, sh.left, sh.top, sh.width, sh.height, sh.has_text_frame and sh.text_frame.text) for sh in sl.shapes]
        assert a == b, n
        ca = [sh.chart for sh in src.slides[0].shapes if sh.has_chart]
        cb = [sh.chart for sh in sl.shapes if sh.has_chart]
        assert len(ca) == len(cb), n
        for x, y in zip(ca, cb):
            assert x.part.chart_workbook.xlsx_part.blob == y.part.chart_workbook.xlsx_part.blob, n
            assert etree.tostring(x._chartSpace) == etree.tostring(y._chartSpace), n
    print(OUT, f'{len(check.slides)} slides, {round(Emu(check.slide_width).mm, 1)} x {round(Emu(check.slide_height).mm, 1)} mm')


if __name__ == '__main__':
    main()
