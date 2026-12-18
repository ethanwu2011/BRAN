"""Compare candidate colors for the shared block and for gray under simulated color vision deficiency."""
import itertools, numpy as np
from cvd_check import hex2rgb, lab, simulate
for gray in ["#8C8C8C", "#B0B0B0"]:
    for shared in ["#000000", "#332288", "#5E3C99", "#882255", "#6A3D9A", "#7B3294"]:
        cols = {"eye": "#0072B2", "blood": "#D55E00", "shared": shared, "other": gray}
        out = []
        for kind in ["normal", "protanopia", "deuteranopia", "tritanopia"]:
            labs = {k: lab(simulate(hex2rgb(v), kind)) for k, v in cols.items()}
            d = {f"{a}-{b}": float(np.linalg.norm(labs[a] - labs[b])) for a, b in itertools.combinations(cols, 2)}
            p = min(d, key=d.get); out.append(f"{kind[:5]} {p} {d[p]:.0f}")
        print(gray, shared, " | ".join(out))
