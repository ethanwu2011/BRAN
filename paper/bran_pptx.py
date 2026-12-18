"""Shared toolkit for the BRAN figures, built as editable PowerPoint files.

Every figure is one slide at print size (180 mm wide). Plots are native
PowerPoint charts whose data live in the embedded workbook, so a value or a
color can be changed in PowerPoint with Edit Data or Format Data Series.
Schematics are plain rectangles, lines and connectors. Icons are Font Awesome
Free 6.6.0 (CC BY 4.0), embedded as SVG with a PNG fallback.

Style rules shared by all figures.
- Colors. Eye or retina is blue, blood or clinical is red, shared or
  both is near-black, everything else is gray. Blue is Okabe and Ito blue and
  red is the ColorBrewer Set1 red. They stay far apart under simulated
  protanopia, deuteranopia and tritanopia (palette/cvd_check.py).
- No rounded corners and no filled decorative boxes. Rectangles are square.
- Arial throughout. 6 pt for most text, 7 pt for panel titles, 8 pt bold
  for panel letters.
"""
from __future__ import annotations

import copy
import subprocess
import tempfile
import hashlib
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_MARKER_STYLE, XL_TICK_MARK, XL_TICK_LABEL_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
ICON_DIR = HERE / "icons" / "svg"
SOFFICE = bran_paper_config.SOFFICE

# Palette
EYE = "0072B2"        # retina, eye, retinal-associated block
BLOOD = "E41A1C"      # blood, clinical values, clinical-associated block (red)
SHARED = "222222"     # shared block, both inputs, BRAN in comparisons
GRAY = "B0B0B0"       # other, comparators, reference
MIDGRAY = "7F7F7F"    # secondary text and reference lines
INK = "000000"        # text and axes
WHITE = "FFFFFF"

# Bars follow the SpiceMix bar grammar (pastel fills, thin dark outline on
# every bar, intervals, boxed axes, values printed above the bars). Fills are
# tints of the palette, so eye stays blue and blood stays red, only softer.
def _tint(h, f):
    return "".join(f"{round(c + (255 - c) * f):02X}" for c in (int(h[i:i + 2], 16) for i in (0, 2, 4)))


BAR_EDGE = "22262E"            # thin dark outline on every bar
BRAN_BAR = "3A4150"            # BRAN, the model of interest (slate, softer than near-black)
EYE_FILL = _tint(EYE, 0.50)    # retina, light blue
BLOOD_FILL = _tint(BLOOD, 0.50)  # blood or clinical, light red
GRAY_FILL = "CDD1D8"           # comparators and references

FONT = "Arial"
SIZE = 6
TITLE = 7
LETTER = 8
AXIS_PT = 0.5
LINE_PT = 0.75

DML = "http://schemas.openxmlformats.org/drawingml/2006/main"
CNS = "http://schemas.openxmlformats.org/drawingml/2006/chart"
RNS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def mm(v: float) -> Emu:
    return Emu(int(round(v * 36000)))


_FONTS = {}


def text_width(s: str, size=SIZE, bold=False) -> float:
    """Width in mm of one line of Arial at `size` points."""
    from PIL import ImageFont
    key = bold
    if key not in _FONTS:
        f = bran_paper_config.arial_path(bold)
        _FONTS[key] = ImageFont.truetype(f, 100)
    return max(_FONTS[key].getlength(line) for line in str(s).split("\n")) / 100 * size * 0.35278


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


# Figure
class Figure:
    """One slide sized to the printed figure."""

    def __init__(self, width_mm: float = 180, height_mm: float = 120):
        self.prs = Presentation()
        self.prs.slide_width = mm(width_mm)
        self.prs.slide_height = mm(height_mm)
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.shapes = self.slide.shapes
        self.width_mm = width_mm
        self.height_mm = height_mm
        self._svg_n = 0

    # Text
    def text(self, x, y, w, h, s, size=SIZE, bold=False, color=INK, align="l",
             anchor="t", italic=False, name=None, runs=None, line_spacing=None, wrap=True):
        """Text box with no padding. `runs` is a list of lines, each a list of
        (text, {bold, color, italic, size}) tuples, for mixed styling."""
        tb = self.shapes.add_textbox(mm(x), mm(y), mm(w), mm(h))
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap = wrap
        tf.auto_size = None
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
        lines = runs if runs is not None else [[(ln, {})] for ln in str(s).split("\n")]
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
            if line_spacing:
                p.line_spacing = line_spacing
            for txt, st in line:
                r = p.add_run()
                r.text = txt
                f = r.font
                f.name = FONT
                f.size = Pt(st.get("size", size))
                f.bold = st.get("bold", bold)
                f.italic = st.get("italic", italic)
                f.color.rgb = rgb(st.get("color", color))
        return tb

    def letter(self, x, y, ch, title=None):
        """Panel letter, optionally followed by a short panel title."""
        runs = [[(ch, {"bold": True, "size": LETTER})]]
        w = text_width(ch, LETTER, True)
        if title:
            runs[0].append(("  " + title, {"bold": True, "size": TITLE}))
            w += text_width("  " + title, TITLE, True)
        # Box sized to its text with no wrapping, so it never runs off the slide.
        return self.text(x, y, w + 0.8, 4, "", runs=runs, name=f"Panel {ch}", wrap=False)

    # Shapes
    def rect(self, x, y, w, h, fill=None, line=INK, width=LINE_PT, dash=None, name=None,
             pattern=None):
        """Square-cornered rectangle. `pattern` gives a hatched fill in that color."""
        s = self.shapes.add_shape(MSO_SHAPE.RECTANGLE, mm(x), mm(y), mm(w), mm(h))
        if name:
            s.name = name
        s.shadow.inherit = False
        if pattern:
            sp = s._element.spPr
            for tag in ("a:solidFill", "a:noFill", "a:gradFill", "a:pattFill"):
                for el in sp.findall(qn(tag)):
                    sp.remove(el)
            patt = parse_xml(
                f'<a:pattFill xmlns:a="{DML}" prst="wdUpDiag"><a:fgClr><a:srgbClr val="{pattern}"/></a:fgClr>'
                f'<a:bgClr><a:srgbClr val="FFFFFF"/></a:bgClr></a:pattFill>')
            geom = sp.find(qn("a:prstGeom"))
            geom.addnext(patt)
        elif fill:
            s.fill.solid()
            s.fill.fore_color.rgb = rgb(fill)
        else:
            s.fill.background()
        if line:
            s.line.color.rgb = rgb(line)
            s.line.width = Pt(width)
            if dash:
                s.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        else:
            s.line.fill.background()
        s.text_frame.text = ""
        _strip_style(s)
        return s

    def oval(self, x, y, d, fill=INK, line=None, width=LINE_PT, name=None):
        s = self.shapes.add_shape(MSO_SHAPE.OVAL, mm(x - d / 2), mm(y - d / 2), mm(d), mm(d))
        if name:
            s.name = name
        s.shadow.inherit = False
        if fill:
            s.fill.solid()
            s.fill.fore_color.rgb = rgb(fill)
        else:
            s.fill.background()
        if line:
            s.line.color.rgb = rgb(line)
            s.line.width = Pt(width)
        else:
            s.line.fill.background()
        _strip_style(s)
        return s

    def line(self, x1, y1, x2, y2, color=INK, width=LINE_PT, dash=False, arrow=False,
             kind="straight", name=None):
        k = {"straight": MSO_CONNECTOR.STRAIGHT, "elbow": MSO_CONNECTOR.ELBOW,
             "curve": MSO_CONNECTOR.CURVE}[kind]
        c = self.shapes.add_connector(k, mm(x1), mm(y1), mm(x2), mm(y2))
        if name:
            c.name = name
        _style_line(c, color, width, dash, arrow)
        return c

    def connect(self, a, a_site, b, b_site, color=INK, width=LINE_PT, dash=False,
                arrow=True, kind="elbow", name=None):
        """Connector glued to two shapes, so it follows them when they move.
        Sites on a rectangle are 0 top, 1 left, 2 bottom, 3 right."""
        k = {"straight": MSO_CONNECTOR.STRAIGHT, "elbow": MSO_CONNECTOR.ELBOW,
             "curve": MSO_CONNECTOR.CURVE}[kind]
        c = self.shapes.add_connector(k, 0, 0, 0, 0)
        c.begin_connect(a, a_site)
        c.end_connect(b, b_site)
        if kind == "elbow" and a_site in (1, 3) and b_site in (0, 2):
            # Side to top or bottom needs one bend. bentConnector3 (two bends)
            # would reach a top or bottom site sideways in PowerPoint.
            geom = c._element.spPr.find(qn("a:prstGeom"))
            geom.set("prst", "bentConnector2")
            av = geom.find(qn("a:avLst"))
            if av is not None:
                for gd in list(av):
                    av.remove(gd)
        if name:
            c.name = name
        _style_line(c, color, width, dash, arrow)
        return c

    def icon(self, name, x, y, size, color=INK, label=None):
        """Font Awesome icon, embedded as SVG with a PNG fallback."""
        svg = (ICON_DIR / f"{name}.svg").read_text()
        svg = svg.replace("<path ", f'<path fill="#{color}" ', 1)
        with tempfile.TemporaryDirectory() as td:
            sp, pp = Path(td) / "i.svg", Path(td) / "i.png"
            sp.write_text(svg)
            subprocess.run(["rsvg-convert", "-h", "512", "-o", str(pp), str(sp)], check=True)
            pic = self.shapes.add_picture(str(pp), mm(x), mm(y), height=mm(size))
        self._svg_n += 1
        # The part name comes from the icon content and its order, so a rebuild
        # writes the same bytes. The toolkit uses no random numbers.
        digest = hashlib.sha1(svg.encode()).hexdigest()[:8]
        part = Part(PackURI(f"/ppt/media/fa_{self._svg_n:03d}_{digest}.svg"), "image/svg+xml",
                    self.prs.part.package, svg.encode())
        rid = self.slide.part.relate_to(part, RT.IMAGE)
        blip = pic._element.find(".//" + qn("a:blip"))
        blip.append(parse_xml(
            f'<a:extLst xmlns:a="{DML}"><a:ext uri="{{96DAC541-7B7A-43D3-8B79-37D633B846F1}}">'
            f'<asvg:svgBlip xmlns:asvg="http://schemas.microsoft.com/office/drawing/2016/SVG/main" '
            f'xmlns:r="{RNS}" r:embed="{rid}"/></a:ext></a:extLst>'))
        pic.name = label or f"Icon {name}"
        return pic

    def group(self, shapes, name):
        """Group shapes so they move together in PowerPoint."""
        grp = self.shapes.add_group_shape(shapes)
        grp.name = name
        return grp

    # Output
    def save(self, path: Path, render=True):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(path)
        normalize_pptx(path)
        if render and bran_paper_config.render_enabled():
            render_pptx(path)
        return path


FIXED_ZIP_TIME = (2026, 12, 13, 0, 0, 0)
FIXED_ISO_TIME = "2026-12-13T00:00:00Z"


def _normalize_zip(data: bytes) -> bytes:
    """Rewrite a zip (pptx or embedded xlsx) with fixed timestamps and fixed
    creation dates in docProps/core.xml, keeping entry order and content, so
    the same inputs always give the same bytes."""
    import io
    import re
    import zipfile
    zin = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            b = zin.read(info.filename)
            if info.filename.endswith(".xlsx"):
                b = _normalize_zip(b)
            if info.filename == "docProps/core.xml":
                b = re.sub(rb"(<dcterms:(?:created|modified)[^>]*>)[^<]*(</dcterms:)",
                           rb"\g<1>" + FIXED_ISO_TIME.encode() + rb"\g<2>", b)
            zi = zipfile.ZipInfo(info.filename, date_time=FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zout.writestr(zi, b)
    return out.getvalue()


def normalize_pptx(path: Path):
    path = Path(path)
    path.write_bytes(_normalize_zip(path.read_bytes()))


# PDF export settings. By default LibreOffice stores pictures as JPEG and
# downsamples them to 300 ppi, which blurs the BioRender artwork. These
# options keep every picture lossless (Flate) at the resolution of the file
# embedded in the slide.
PDF_FILTER = ('pdf:impress_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},'
              '"ReduceImageResolution":{"type":"boolean","value":"false"}}')


def _encoded_pdf_images(pdf: Path) -> list[str]:
    """Lines of `pdfimages -list` for pictures stored as JPEG, JPEG 2000, JBIG2
    or CCITT rather than as plain (Flate) image data."""
    out = subprocess.run(["pdfimages", "-list", str(pdf)], check=True, capture_output=True, text=True).stdout
    rows = [ln.split() for ln in out.splitlines()[2:] if ln.strip()]
    return [" ".join(r) for r in rows if r[8] != "image"]


def render_pptx(path: Path, dpi=600):
    """Render PDF and PNG previews with LibreOffice. PowerPoint is the reference
    renderer, so the previews serve only as a check."""
    path = Path(path)
    # A private LibreOffice profile per call, so parallel renders do not collide.
    with tempfile.TemporaryDirectory(prefix="bran_lo_") as prof:
        subprocess.run([SOFFICE, f"-env:UserInstallation=file://{prof}", "--headless",
                        "--convert-to", PDF_FILTER, "--outdir", str(path.parent), str(path)],
                       check=True, capture_output=True, timeout=300)
    pdf = path.with_suffix(".pdf")
    encoded = _encoded_pdf_images(pdf)
    assert not encoded, f"{pdf.name} holds compressed pictures, so the export options were ignored: {encoded}"
    subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf),
                    str(path.with_suffix(""))], check=True)
    return pdf


def _strip_style(shape):
    """Remove the theme style reference so no theme shadow or fill leaks in."""
    st = shape._element.find(qn("p:style"))
    if st is not None:
        shape._element.remove(st)


def _style_line(c, color, width, dash, arrow):
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    ln = c.line._get_or_add_ln()
    if arrow:
        ln.append(parse_xml(f'<a:tailEnd xmlns:a="{DML}" type="triangle" w="med" len="med"/>'))
    _strip_style(c)


# Native charts
class Scatter:
    """Native XY chart with a fixed inner plot area.

    The inner plot area is pinned with a manual layout, so `to_slide` maps a
    data point to its position on the slide. That lets text labels sit next
    to points while the points themselves stay chart data.
    """

    def __init__(self, fig: Figure, x, y, w, h, xlim, ylim, inner=(0.12, 0.04, 0.84, 0.80),
                 name="Chart"):
        self.fig, self.x, self.y, self.w, self.h = fig, x, y, w, h
        self.xlim, self.ylim, self.inner = xlim, ylim, inner
        self.series_specs = []
        self.name = name

    def add(self, name, xs, ys, color=INK, size=3, marker="circle", filled=True,
            line=False, dash=False, line_width=LINE_PT, sizes=None, xerr=None, yerr=None,
            err_color=None, edge=None, ref=False):
        """`ref` marks a two-point reference line (diagonal, zero line)."""
        self.series_specs.append(dict(name=name, xs=list(xs), ys=list(ys), color=color, size=size,
                                      marker=marker, filled=filled, line=line, dash=dash,
                                      line_width=line_width, sizes=sizes, xerr=xerr, yerr=yerr,
                                      err_color=err_color, edge=edge, ref=ref))
        return self

    def interval(self, name, lo, hi, y, color=SHARED, width=LINE_PT, vertical=False):
        """A confidence interval drawn as a two-point line series. LibreOffice
        does not draw custom error bars, so intervals are line series, which
        PowerPoint and LibreOffice both draw and Edit Data shows."""
        xs, ys = ([y, y], [lo, hi]) if vertical else ([lo, hi], [y, y])
        self.series_specs.append(dict(name=name, xs=xs, ys=ys, color=color, size=2, marker="none",
                                      filled=True, line=True, dash=False, line_width=width,
                                      sizes=None, xerr=None, yerr=None, err_color=None, edge=None,
                                      ref=False))
        return self

    def build(self, xaxis=None, yaxis=None):
        # LibreOffice drops an XY series that precedes a longer one. Reference
        # lines (two points, no markers) are stretched to the longest length,
        # then series are ordered longest first. PowerPoint does not need this
        # but the LibreOffice previews do, and it costs nothing in PowerPoint.
        nmax = max(len(s["xs"]) for s in self.series_specs)
        for s in self.series_specs:
            if s["ref"] and len(s["xs"]) == 2 and nmax > 2:
                (x0, x1), (y0, y1) = s["xs"], s["ys"]
                s["xs"] = [x0 + (x1 - x0) * i / (nmax - 1) for i in range(nmax)]
                s["ys"] = [y0 + (y1 - y0) * i / (nmax - 1) for i in range(nmax)]
        self.series_specs = sorted(self.series_specs, key=lambda s: -len(s["xs"]))
        cd = XyChartData()
        for s in self.series_specs:
            ser = cd.add_series(s["name"])
            for a, b in zip(s["xs"], s["ys"]):
                ser.add_data_point(a, b)
        gf = self.fig.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, mm(self.x), mm(self.y),
                                       mm(self.w), mm(self.h), cd)
        gf.name = self.name
        chart = gf.chart
        chart.has_legend = False
        chart.font.name = FONT
        chart.font.size = Pt(SIZE)
        chart.font.color.rgb = rgb(INK)
        for spec, ser in zip(self.series_specs, chart.series):
            _format_series(ser, spec)
        _relayout_workbook(chart, self.series_specs)
        xa, ya = chart.category_axis, chart.value_axis
        _format_axis(xa, self.xlim, xaxis or {})
        _format_axis(ya, self.ylim, yaxis or {})
        _clean_chart(chart, self.inner)
        self.chart = chart
        self.frame = gf
        return chart

    def to_slide(self, dx, dy):
        lx, ly, lw, lh = self.inner
        fx = (dx - self.xlim[0]) / (self.xlim[1] - self.xlim[0])
        fy = (dy - self.ylim[0]) / (self.ylim[1] - self.ylim[0])
        return (self.x + (lx + fx * lw) * self.w, self.y + (ly + (1 - fy) * lh) * self.h)

    def plot_box(self):
        lx, ly, lw, lh = self.inner
        return (self.x + lx * self.w, self.y + ly * self.h, lw * self.w, lh * self.h)


def _format_series(ser, spec):
    m = ser.marker
    if spec["marker"] == "none":
        m.style = XL_MARKER_STYLE.NONE
    else:
        m.style = {"circle": XL_MARKER_STYLE.CIRCLE, "square": XL_MARKER_STYLE.SQUARE,
                   "diamond": XL_MARKER_STYLE.DIAMOND, "triangle": XL_MARKER_STYLE.TRIANGLE,
                   "dash": XL_MARKER_STYLE.DASH}[spec["marker"]]
        m.size = max(2, min(72, int(round(spec["size"]))))
        if spec["filled"]:
            m.format.fill.solid()
            m.format.fill.fore_color.rgb = rgb(spec["color"])
        else:
            m.format.fill.solid()
            m.format.fill.fore_color.rgb = rgb(WHITE)
        m.format.line.color.rgb = rgb(spec["edge"] or spec["color"])
        m.format.line.width = Pt(0.5)
    if spec["line"]:
        ser.format.line.color.rgb = rgb(spec["color"])
        ser.format.line.width = Pt(spec["line_width"])
        if spec["dash"]:
            ser.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    else:
        ser.format.line.fill.background()
    ser.smooth = False
    if spec["sizes"] is not None:
        for i, sz in enumerate(spec["sizes"]):
            pm = ser.points[i].marker
            pm.style = m.style
            pm.size = max(2, min(72, int(round(sz))))
            pm.format.fill.solid()
            pm.format.fill.fore_color.rgb = rgb(spec["color"] if spec["filled"] else WHITE)
            pm.format.line.color.rgb = rgb(spec["edge"] or spec["color"])
            pm.format.line.width = Pt(0.5)


def _col(i):
    out = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        out = chr(65 + r) + out
    return out


def _numref(ref, vals):
    pts = "".join(f'<c:pt idx="{i}"><c:v>{float(v)!r}</c:v></c:pt>' for i, v in enumerate(vals))
    return (f'<c:numRef><c:f>{ref}</c:f><c:numCache><c:formatCode>General</c:formatCode>'
            f'<c:ptCount val="{len(vals)}"/>{pts}</c:numCache></c:numRef>')


def _relayout_workbook(chart, specs):
    """Give every series its own pair of columns in the embedded workbook,
    with its error bar distances in the next two columns.

    python-pptx stacks all XY series in columns A and B. PowerPoint reads
    that, but LibreOffice drops series from it, and error bars stored as
    literals are not editable. Side-by-side columns work in both, and Edit
    Data in PowerPoint then shows each series and its intervals."""
    import io
    import xlsxwriter
    buf = io.BytesIO()
    wb = xlsxwriter.Workbook(buf, {"in_memory": True})
    ws = wb.add_worksheet("Sheet1")
    sers = chart._chartSpace.findall(".//" + qn("c:ser"))
    col = 0
    for spec, ser in zip(specs, sers):
        xs, ys = [float(v) for v in spec["xs"]], [float(v) for v in spec["ys"]]
        n = len(xs)
        xc, yc = _col(col), _col(col + 1)
        ws.write(0, col, f"{spec['name']} x")
        ws.write(0, col + 1, spec["name"])
        for r, (a, b) in enumerate(zip(xs, ys)):
            ws.write_number(r + 1, col, a)
            ws.write_number(r + 1, col + 1, b)
        ser.find(qn("c:tx")).find(qn("c:strRef")).find(qn("c:f")).text = f"Sheet1!${yc}$1"
        ser.find(qn("c:xVal")).find(qn("c:numRef")).find(qn("c:f")).text = f"Sheet1!${xc}$2:${xc}${n + 1}"
        ser.find(qn("c:yVal")).find(qn("c:numRef")).find(qn("c:f")).text = f"Sheet1!${yc}$2:${yc}${n + 1}"
        col += 2
        for direction, err in (("x", spec["xerr"]), ("y", spec["yerr"])):
            if err is None:
                continue
            minus, plus = [float(v) for v in err[0]], [float(v) for v in err[1]]
            mc, pc = _col(col), _col(col + 1)
            ws.write(0, col, f"{spec['name']} {direction} lower distance")
            ws.write(0, col + 1, f"{spec['name']} {direction} upper distance")
            for r, (a, b) in enumerate(zip(minus, plus)):
                ws.write_number(r + 1, col, a)
                ws.write_number(r + 1, col + 1, b)
            color = spec["err_color"] or spec["color"]
            el = parse_xml(
                f'<c:errBars xmlns:c="{CNS}" xmlns:a="{DML}"><c:errDir val="{direction}"/>'
                f'<c:errBarType val="both"/><c:errValType val="cust"/><c:noEndCap val="0"/>'
                f'<c:plus>{_numref(f"Sheet1!${pc}$2:${pc}${n + 1}", plus)}</c:plus>'
                f'<c:minus>{_numref(f"Sheet1!${mc}$2:${mc}${n + 1}", minus)}</c:minus>'
                f'<c:spPr><a:ln w="{int(LINE_PT * 12700)}"><a:solidFill><a:srgbClr val="{color}"/>'
                f'</a:solidFill></a:ln></c:spPr></c:errBars>')
            ser.find(qn("c:xVal")).addprevious(el)
            col += 2
    wb.close()
    chart.part.chart_workbook.update_from_xlsx_blob(buf.getvalue())


def _format_axis(ax, lim, opt):
    ax.minimum_scale, ax.maximum_scale = lim
    if "major" in opt:
        ax.major_unit = opt["major"]
    ax.has_major_gridlines = False
    ax.has_minor_gridlines = False
    ax.major_tick_mark = XL_TICK_MARK.NONE if opt.get("no_ticks") else XL_TICK_MARK.OUTSIDE
    ax.minor_tick_mark = XL_TICK_MARK.NONE
    tl = ax.tick_labels
    tl.font.size = Pt(SIZE)
    tl.font.name = FONT
    tl.font.color.rgb = rgb(INK)
    if "fmt" in opt:
        tl.number_format = opt["fmt"]
        tl.number_format_is_linked = False
    if opt.get("hide_labels"):
        ax.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    if opt.get("hide"):
        ax.visible = False
    ax.format.line.color.rgb = rgb(INK)
    ax.format.line.width = Pt(AXIS_PT)
    if opt.get("hide_line"):
        ax.format.line.fill.background()
    if opt.get("title"):
        ax.has_title = True
        tf = ax.axis_title.text_frame
        tf.text = opt["title"]
        for p in tf.paragraphs:
            for r in p.runs:
                r.font.size = Pt(SIZE)
                r.font.bold = False
                r.font.name = FONT
                r.font.color.rgb = rgb(INK)
    if "cross_at" in opt:
        # Where the perpendicular axis crosses this one.
        el = ax._element
        for tag in ("c:crosses", "c:crossesAt"):
            for e in el.findall(qn(tag)):
                el.remove(e)
        cross = parse_xml(f'<c:crossesAt xmlns:c="{CNS}" val="{opt["cross_at"]}"/>')
        el.find(qn("c:crossAx")).addnext(cross)


def _clean_chart(chart, inner):
    cs = chart._chartSpace
    # Square corners and no chart border or fill.
    rc = cs.find(qn("c:roundedCorners"))
    if rc is None:
        rc = parse_xml(f'<c:roundedCorners xmlns:c="{CNS}" val="0"/>')
        cs.insert(0, rc)
    else:
        rc.set("val", "0")
    for old in cs.findall(qn("c:spPr")):
        cs.remove(old)
    sp = parse_xml(f'<c:spPr xmlns:c="{CNS}" xmlns:a="{DML}"><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>')
    tx = cs.find(qn("c:txPr"))
    if tx is not None:
        tx.addprevious(sp)
    else:
        cs.find(qn("c:chart")).addnext(sp)
    pa = cs.find(qn("c:chart")).find(qn("c:plotArea"))
    for old in pa.findall(qn("c:layout")):
        pa.remove(old)
    lx, ly, lw, lh = inner
    pa.insert(0, parse_xml(
        f'<c:layout xmlns:c="{CNS}"><c:manualLayout><c:layoutTarget val="inner"/>'
        f'<c:xMode val="edge"/><c:yMode val="edge"/><c:x val="{lx}"/><c:y val="{ly}"/>'
        f'<c:w val="{lw}"/><c:h val="{lh}"/></c:manualLayout></c:layout>'))
    psp = pa.find(qn("c:spPr"))
    if psp is not None:
        pa.remove(psp)
    pa.append(parse_xml(f'<c:spPr xmlns:c="{CNS}" xmlns:a="{DML}"><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>'))
    ch = cs.find(qn("c:chart"))
    atd = ch.find(qn("c:autoTitleDeleted"))
    if atd is None:
        ch.insert(0, parse_xml(f'<c:autoTitleDeleted xmlns:c="{CNS}" val="1"/>'))
    else:
        atd.set("val", "1")


def chart_values(pptx_path):
    """Read back every series from every chart in a deck, for checks."""
    prs = Presentation(pptx_path)
    out = []
    for slide in prs.slides:
        for shp in slide.shapes:
            if getattr(shp, "has_chart", False) and shp.has_chart:
                for plot in shp.chart.plots:
                    for s in plot.series:
                        xs = list(s.iter_values()) if not hasattr(s, "values") else list(s.values)
                        out.append((shp.name, s.name, xs))
    return out


# Native bar charts
class Bars:
    """Native PowerPoint bar chart (horizontal) or column chart (vertical).

    Each series can carry 95% intervals. They are stored as two extra columns
    in the embedded workbook and drawn as custom error bars, which both
    PowerPoint and LibreOffice draw for bar charts. Categories read top to
    bottom for horizontal bars. Bars start at the value axis minimum (0.5 for
    AUROC, chance level) when zero is below the axis range.

    `colors` gives one fill per category (for example the modality of each
    model). `open_=True` draws white bars with a colored outline.
    """

    def __init__(self, fig: Figure, x, y, w, h, categories, vlim, horizontal=True,
                 inner=(0.25, 0.04, 0.70, 0.80), name="Bar chart", gap_width=60, overlap=0):
        self.fig, self.x, self.y, self.w, self.h = fig, x, y, w, h
        self.categories = list(categories)
        self.vlim, self.horizontal, self.inner, self.name = vlim, horizontal, inner, name
        self.gap_width, self.overlap = gap_width, overlap
        self.series_specs = []

    def add(self, name, values, lo=None, hi=None, color=INK, colors=None, open_=False,
            err_color=INK, line_width=0.5, edge=BAR_EDGE):
        """`edge` is the outline color. The SpiceMix default is a thin dark
        outline on every bar (BAR_EDGE). Pass edge=None to outline a bar in
        its own fill color."""
        self.series_specs.append(dict(name=name, values=[float(v) for v in values],
                                      lo=None if lo is None else [float(v) for v in lo],
                                      hi=None if hi is None else [float(v) for v in hi],
                                      color=color, colors=colors, open_=open_, err_color=err_color,
                                      line_width=line_width, edge=edge))
        return self

    def build(self, vaxis=None, caxis=None, boxed=True):
        """`boxed` draws a thin frame around the plot area (SpiceMix style)."""
        from pptx.chart.data import CategoryChartData
        from pptx.enum.chart import XL_AXIS_CROSSES
        cd = CategoryChartData()
        cd.categories = self.categories
        for s in self.series_specs:
            cd.add_series(s["name"], s["values"])
        kind = XL_CHART_TYPE.BAR_CLUSTERED if self.horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
        gf = self.fig.shapes.add_chart(kind, mm(self.x), mm(self.y), mm(self.w), mm(self.h), cd)
        gf.name = self.name
        chart = gf.chart
        chart.has_legend = False
        chart.font.name = FONT
        chart.font.size = Pt(SIZE)
        chart.font.color.rgb = rgb(INK)
        plot = chart.plots[0]
        plot.gap_width = self.gap_width
        plot.overlap = self.overlap
        plot.vary_by_categories = False
        for spec, ser in zip(self.series_specs, plot.series):
            ser.invert_if_negative = False
            self._style_fill(ser.format, spec["color"], spec["open_"], spec["line_width"], spec["edge"])
            if spec["colors"]:
                for i, c in enumerate(spec["colors"]):
                    self._style_fill(ser.points[i].format, c, spec["open_"], spec["line_width"], spec["edge"])
        self._relayout(chart)
        va, ca = chart.value_axis, chart.category_axis
        _format_axis(va, self.vlim, vaxis or {})
        copt = caxis or {}
        ca.has_major_gridlines = False
        ca.major_tick_mark = XL_TICK_MARK.NONE
        ca.minor_tick_mark = XL_TICK_MARK.NONE
        ca.tick_labels.font.size = Pt(SIZE)
        ca.tick_labels.font.name = FONT
        ca.tick_labels.font.color.rgb = rgb(INK)
        ca.format.line.color.rgb = rgb(INK)
        ca.format.line.width = Pt(AXIS_PT)
        if copt.get("hide_labels"):
            ca.tick_label_position = XL_TICK_LABEL_POSITION.NONE
        if self.horizontal:
            # First category on top. With the category order reversed the value
            # axis has to cross at the last category to stay at the bottom.
            ca.reverse_order = True
            vel = va._element
            for e in vel.findall(qn("c:crosses")) + vel.findall(qn("c:crossesAt")):
                vel.remove(e)
            vel.find(qn("c:crossAx")).addnext(parse_xml(f'<c:crosses xmlns:c="{CNS}" val="max"/>'))
        _clean_chart(chart, self.inner)
        if boxed:
            pa = chart._chartSpace.find(qn("c:chart")).find(qn("c:plotArea"))
            for old in pa.findall(qn("c:spPr")):
                pa.remove(old)
            pa.append(parse_xml(
                f'<c:spPr xmlns:c="{CNS}" xmlns:a="{DML}"><a:noFill/><a:ln w="{int(0.6 * 12700)}">'
                f'<a:solidFill><a:srgbClr val="{INK}"/></a:solidFill></a:ln></c:spPr>'))
        self.chart, self.frame = chart, gf
        return chart

    def bar_center(self, cat_i, ser_i):
        """Slide coordinate of the center of one bar (across the category
        direction), for clustered bars with overlap 0."""
        px, py, pw, ph = self.plot_box()
        n_cat, n_ser = len(self.categories), len(self.series_specs)
        span = ph if self.horizontal else pw
        wc = span / n_cat
        bw = wc / (n_ser + self.gap_width / 100.0)
        start = (py if self.horizontal else px) + cat_i * wc + self.gap_width / 100.0 * bw / 2
        return start + (ser_i + 0.5) * bw

    def value_labels(self, fmt=lambda v: f"{v:.3f}", bold_series=(), size=SIZE - 0.5, offset=0.7,
                     color=INK, series=None):
        """Print each value just beyond its upper interval (or the bar end),
        as editable text boxes, as in SpiceMix."""
        out = []
        for si, spec in enumerate(self.series_specs):
            if series is not None and spec["name"] not in series:
                continue
            for ci, v in enumerate(spec["values"]):
                top = spec["hi"][ci] if spec["hi"] is not None else v
                txt = fmt(v)
                bold = spec["name"] in bold_series
                tw = text_width(txt, size, bold) + 0.6
                c = self.bar_center(ci, si)
                if self.horizontal:
                    x = self.value_to_slide(top) + offset
                    out.append(self.fig.text(x, c - 1.1, tw, 2.2, txt, size=size, bold=bold, color=color,
                                             wrap=False, name=f"Value {spec['name']} {self.categories[ci]}"))
                else:
                    y = self.value_to_slide(top) - offset - 2.2
                    out.append(self.fig.text(c - tw / 2, y, tw, 2.2, txt, size=size, bold=bold, color=color,
                                             align="c", wrap=False,
                                             name=f"Value {spec['name']} {self.categories[ci]}"))
        return out

    @staticmethod
    def _style_fill(fmt, color, open_, width, edge=BAR_EDGE):
        fmt.fill.solid()
        fmt.fill.fore_color.rgb = rgb(WHITE if open_ else color)
        fmt.line.color.rgb = rgb(edge or color)
        fmt.line.width = Pt(width if not open_ else max(width, 0.75))

    def _relayout(self, chart):
        """Workbook with categories in A, one column per series, then each
        series' lower and upper interval distances. Error bars point at them."""
        import io
        import xlsxwriter
        buf = io.BytesIO()
        wb = xlsxwriter.Workbook(buf, {"in_memory": True})
        ws = wb.add_worksheet("Sheet1")
        n = len(self.categories)
        ws.write(0, 0, "Category")
        for r, c in enumerate(self.categories):
            ws.write(r + 1, 0, c)
        sers = chart._chartSpace.findall(".//" + qn("c:ser"))
        col = 1
        for spec in self.series_specs:
            ws.write(0, col, spec["name"])
            for r, v in enumerate(spec["values"]):
                ws.write_number(r + 1, col, v)
            col += 1
        for spec, ser in zip(self.series_specs, sers):
            k = self.series_specs.index(spec) + 1
            vc = _col(k)
            ser.find(qn("c:tx")).find(qn("c:strRef")).find(qn("c:f")).text = f"Sheet1!${vc}$1"
            ser.find(qn("c:cat")).find(".//" + qn("c:f")).text = f"Sheet1!$A$2:$A${n + 1}"
            ser.find(qn("c:val")).find(qn("c:numRef")).find(qn("c:f")).text = f"Sheet1!${vc}$2:${vc}${n + 1}"
            if spec["lo"] is None:
                continue
            minus = [v - l for v, l in zip(spec["values"], spec["lo"])]
            plus = [h - v for v, h in zip(spec["values"], spec["hi"])]
            mc, pc = _col(col), _col(col + 1)
            ws.write(0, col, f"{spec['name']} lower distance")
            ws.write(0, col + 1, f"{spec['name']} upper distance")
            for r, (a, b) in enumerate(zip(minus, plus)):
                ws.write_number(r + 1, col, a)
                ws.write_number(r + 1, col + 1, b)
            el = parse_xml(
                f'<c:errBars xmlns:c="{CNS}" xmlns:a="{DML}">'
                f'<c:errBarType val="both"/><c:errValType val="cust"/><c:noEndCap val="0"/>'
                f'<c:plus>{_numref(f"Sheet1!${pc}$2:${pc}${n + 1}", plus)}</c:plus>'
                f'<c:minus>{_numref(f"Sheet1!${mc}$2:${mc}${n + 1}", minus)}</c:minus>'
                f'<c:spPr><a:ln w="{int(0.5 * 12700)}"><a:solidFill><a:srgbClr val="{spec["err_color"]}"/>'
                f'</a:solidFill></a:ln></c:spPr></c:errBars>')
            ser.find(qn("c:cat")).addprevious(el)
            col += 2
        wb.close()
        chart.part.chart_workbook.update_from_xlsx_blob(buf.getvalue())

    def plot_box(self):
        lx, ly, lw, lh = self.inner
        return (self.x + lx * self.w, self.y + ly * self.h, lw * self.w, lh * self.h)

    def value_to_slide(self, v):
        """Slide coordinate (x for horizontal bars, y for columns) of a value."""
        px, py, pw, ph = self.plot_box()
        f = (v - self.vlim[0]) / (self.vlim[1] - self.vlim[0])
        return px + f * pw if self.horizontal else py + (1 - f) * ph

    def category_center(self, i):
        """Slide coordinate of the center of category i (top to bottom or left to right)."""
        px, py, pw, ph = self.plot_box()
        n = len(self.categories)
        return (py + (i + 0.5) * ph / n) if self.horizontal else (px + (i + 0.5) * pw / n)
