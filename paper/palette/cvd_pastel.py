"""Check the pastel bar fills (SpiceMix-style) under simulated color vision deficiency."""
import itertools, numpy as np
from cvd_check import hex2rgb, lab, simulate
def tint(h, f):
    r = [int(h[i:i+2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c + (255 - c) * f):02X}" for c in r)
cols = {"BRAN slate": "#3A4150", "eye fill": tint("#0072B2", 0.55), "blood fill": tint("#E41A1C", 0.55),
        "gray fill": "#CDD1D8", "eye full": "#0072B2", "blood full": "#E41A1C"}
print({k: v for k, v in cols.items()})
for kind in ["normal", "protanopia", "deuteranopia", "tritanopia"]:
    L = {k: lab(simulate(hex2rgb(v), kind)) for k, v in cols.items()}
    pairs = [("eye fill", "blood fill"), ("eye fill", "gray fill"), ("blood fill", "gray fill"), ("BRAN slate", "eye full"), ("BRAN slate", "blood full")]
    print(kind, " ".join(f"{a}/{b}={np.linalg.norm(L[a]-L[b]):.0f}" for a, b in pairs))
