"""Compare candidate reds for blood with eye blue, shared near-black and gray
under simulated color vision deficiency. Prints the closest pair and the
eye-blood and blood-shared distances (CIE76 delta E)."""
import itertools, numpy as np
from cvd_check import hex2rgb, lab, simulate
EYES = {"Okabe-Ito blue": "#0072B2", "ColorBrewer blue": "#2166AC"}
REDS = {"current vermillion": "#D55E00", "ColorBrewer red": "#B2182B", "Tol vibrant red": "#CC3311",
        "Set1 red": "#E41A1C", "crimson": "#C8102E", "Tol rose": "#CC6677", "Tol wine": "#882255",
        "carmine": "#A50F15"}
for en, eye in EYES.items():
    for rn, red in REDS.items():
        cols = {"eye": eye, "blood": red, "shared": "#222222", "other": "#B0B0B0"}
        worst, eb, bs = 999, 999, 999
        for kind in ["normal", "protanopia", "deuteranopia", "tritanopia"]:
            L = {k: lab(simulate(hex2rgb(v), kind)) for k, v in cols.items()}
            d = {f"{a}-{b}": float(np.linalg.norm(L[a] - L[b])) for a, b in itertools.combinations(cols, 2)}
            worst = min(worst, min(d.values())); eb = min(eb, d["eye-blood"]); bs = min(bs, d["blood-shared"])
        print(f"{en:17s} {rn:19s} {red}  min eye-blood {eb:5.1f}  min blood-shared {bs:5.1f}  min any pair {worst:5.1f}")
