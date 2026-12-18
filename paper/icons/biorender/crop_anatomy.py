"""Cut single icons out of the BioRender export of the template
"Icon Pack - Anatomy, Physiology and Medicine" (BioRender Team, template
5fbd11f480eb70133f9e548e), exported by the author from BioRender on
13 December 2026 at 300 DPI with a transparent background
(exports/anatomy_physiology_medicine.png, 3000 x 2100 px).

Each icon is taken from a fixed box that holds the drawing and not its label,
then trimmed to the visible pixels. Pixels are not recolored or resampled.
"""
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE / "exports" / "anatomy_physiology_medicine.png"
OUT = HERE / "anatomy"
BOXES = {  # (x0, y0, x1, y1) in export pixels, drawing only
    "heart": (950, 300, 1240, 700),
    "lungs": (1320, 290, 1690, 710),
    "eye": (1730, 340, 2110, 610),
    "kidney": (2180, 320, 2460, 670),
    "brain_lateral": (545, 930, 880, 1325),
    "blood_tube": (2565, 1525, 2665, 1835),
}

im = Image.open(SRC).convert("RGBA")
a = np.asarray(im)
OUT.mkdir(exist_ok=True)
for name, (x0, y0, x1, y1) in BOXES.items():
    crop = a[y0:y1, x0:x1]
    alpha = crop[:, :, 3] > 16
    ys, xs = np.where(alpha)
    t = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    Image.fromarray(t).save(OUT / f"{name}.png")
    print(name, t.shape[1], "x", t.shape[0])
