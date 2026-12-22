"""Figures du rapport. Une couleur par modèle, la même partout."""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR = {"clip": "#257de0", "beit3": "#f47230", "beit3-legende": "#00b894"}
LABEL = {"clip": "CLIP ViT-B/32", "beit3": "BEiT-3 cosinus", "beit3-legende": "BEiT-3 génératif"}
INK, SOFT, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PREC = {"fp32": "FP32", "int8": "8 bits", "int4": "4 bits"}

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": SOFT,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": BASE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "axes.titlesize": 10,
    "axes.titlelocation": "left", "axes.titleweight": "semibold"})


def fr(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def wrap(t, n):
    return "\n".join(textwrap.wrap(t, n))
