"""Cut the three cohort icons of Extended Data Fig. 4a and the patient chart
of Figs. 1 and 2 out of two BioRender library icon packs, exported by the
author as PNG at 300 DPI with a transparent background.

- exports/icon_pack_patient.png, 3000 x 2100 px, the BioRender Team template
  "Icon Pack - Patient" (template 63481d37f6cd3a17c56d1193), exported on
  13 December 2026. Source of the HiRID and INSPIRE icons.
- exports/icon_pack_human_icons.png, 4950 x 3300 px, the author's export
  "Icon Pack - Human Icons" of 5 December 2026. It holds four unlabeled
  drawings (a survey clipboard with a pencil, a standing man, a smartwatch and
  a phone). Source of the KNHANES icon.

Each icon is taken from a fixed box that holds the drawing and not its label,
then trimmed to the visible pixels (alpha above 16), as crop_anatomy.py does.
Every box edge lies in a fully transparent band of the export, and the script
asserts that, so no part of a neighboring drawing or label is cut into the
icon and no part of the icon is cut off. Pixels are not recolored or
resampled, so the same exports always give the same files.

- hirid_icu_ventilator.png, "Patient on respirator" (a patient in an ICU bed
  connected to a ventilator), for HiRID intensive care admissions.
- inspire_patient_iv.png, the adult of "Patient (adult and child)" (an adult in
  a hospital gown holding an IV pole), for INSPIRE surgical patients. The box
  ends in the transparent gap before the child.
- knhanes_survey_clipboard.png, the clipboard with check boxes and the pencil,
  for the KNHANES population health survey.
- patient_chart.png, "Patient chart" (a clipboard holding a patient record),
  for the other clinical values in Figs. 1 and 2.
"""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
EXPORTS = HERE / "exports"
OUT = HERE / "people"
SOURCES = {
    "patient": (EXPORTS / "icon_pack_patient.png", (3000, 2100)),
    "human_icons": (EXPORTS / "icon_pack_human_icons.png", (4950, 3300)),
}
BOXES = {  # name to (source, (x0, y0, x1, y1) in export pixels, drawing only)
    "hirid_icu_ventilator": ("patient", (1860, 460, 2830, 970)),
    "inspire_patient_iv": ("patient", (2100, 1200, 2445, 1905)),
    "knhanes_survey_clipboard": ("human_icons", (1800, 540, 2180, 950)),
    "patient_chart": ("patient", (170, 790, 400, 1110)),
}


def transparent_edges(a, box):
    """True when the one-pixel frame just outside the box is fully transparent,
    so the box cuts through empty space only."""
    x0, y0, x1, y1 = box
    alpha = a[:, :, 3]
    frame = [alpha[y0 - 1, x0 - 1:x1 + 1], alpha[y1, x0 - 1:x1 + 1],
             alpha[y0 - 1:y1 + 1, x0 - 1], alpha[y0 - 1:y1 + 1, x1]]
    return all(int(f.max()) == 0 for f in frame)


arrays = {}
for key, (path, size) in SOURCES.items():
    im = Image.open(path)
    assert im.mode == "RGBA" and im.size == size, (path.name, im.mode, im.size)
    arrays[key] = np.asarray(im)

OUT.mkdir(exist_ok=True)
for name, (key, box) in BOXES.items():
    a = arrays[key]
    assert transparent_edges(a, box), f"{name}, the box edge crosses a drawing or a label"
    x0, y0, x1, y1 = box
    crop = a[y0:y1, x0:x1]
    alpha = crop[:, :, 3] > 16
    ys, xs = np.where(alpha)
    # The visible pixels must not touch the box, or the box would cut the drawing.
    assert ys.min() > 0 and xs.min() > 0 and ys.max() < crop.shape[0] - 1 and xs.max() < crop.shape[1] - 1, name
    t = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    Image.fromarray(t).save(OUT / f"{name}.png")
    print(name, t.shape[1], "x", t.shape[0])
