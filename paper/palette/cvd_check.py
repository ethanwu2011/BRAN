"""Check candidate BRAN palettes under simulated color vision deficiency.

Simulation uses the Machado, Oliveira and Fernandes (2009) matrices at
severity 1.0 applied in linear sRGB. Distance is CIE76 delta E in CIELAB.
"""
import itertools
import numpy as np

MACHADO = {
    "protanopia": np.array([[0.152286, 1.052583, -0.204868],
                            [0.114503, 0.786281, 0.099216],
                            [-0.003882, -0.048116, 1.051998]]),
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968],
                              [0.280085, 0.672501, 0.047413],
                              [-0.011820, 0.042940, 0.968881]]),
    "tritanopia": np.array([[1.255528, -0.076749, -0.178779],
                            [-0.078411, 0.930809, 0.147602],
                            [0.004733, 0.691367, 0.303900]]),
}


def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


def to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def lab(rgb):
    lin = to_linear(rgb)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = m @ lin / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def simulate(rgb, kind):
    if kind == "normal":
        return rgb
    return to_srgb(MACHADO[kind] @ to_linear(rgb))


CANDIDATES = {
    "Okabe-Ito blue, vermillion, reddish purple": {"eye": "#0072B2", "blood": "#D55E00", "shared": "#CC79A7"},
    "Okabe-Ito blue, vermillion, black": {"eye": "#0072B2", "blood": "#D55E00", "shared": "#000000"},
    "Okabe-Ito blue, orange, reddish purple": {"eye": "#0072B2", "blood": "#E69F00", "shared": "#CC79A7"},
    "Tol bright blue, red, purple": {"eye": "#4477AA", "blood": "#EE6677", "shared": "#AA3377"},
    "Old figure teal, rust, purple": {"eye": "#1F7A75", "blood": "#B5502F", "shared": "#5B4A8B"},
}
GRAY = "#8C8C8C"

if __name__ == "__main__":
    for name, pal in CANDIDATES.items():
        cols = dict(pal, other=GRAY)
        print(name)
        for kind in ["normal", "protanopia", "deuteranopia", "tritanopia"]:
            labs = {k: lab(simulate(hex2rgb(v), kind)) for k, v in cols.items()}
            d = {f"{a}-{b}": float(np.linalg.norm(labs[a] - labs[b]))
                 for a, b in itertools.combinations(cols, 2)}
            pair = min(d, key=d.get)
            print(f"   {kind:13s} eye-vs-blood dE {d['eye-blood']:5.1f}   closest pair {pair:13s} dE {d[pair]:5.1f}")
