"""Régénère toutes les figures de results/figures/ à partir des tableaux."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, ScalarFormatter
from common import ROOT, config

from vlmlegers import data
from vlmlegers.plots import BASE, COLOR, INK, LABEL, PREC, SOFT, fr, wrap

cfg, raw = config("generatif")
TAB, FIG = ROOT / "results/tables", ROOT / "results/figures"
J, Js = pd.read_csv(TAB / "juges.csv"), pd.read_csv(TAB / "juges_sous_ensemble.csv")
B, S = pd.read_csv(TAB / "baselines.csv"), json.loads((ROOT / "results/resume.json").read_text("utf8"))
top = S["plafond_humain"]["spearman"]


def save(fig, name):
    for ax in fig.axes:                                # virgule décimale
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.10g}".replace(".", ",")))
    fig.savefig(FIG / f"{name}.png"); fig.savefig(FIG / f"{name}.pdf"); plt.close(fig)


# 1. qui juge comme un humain ?
full = J[J["précision"] == "fp32"].set_index("id")
items = [(r["méthode"], r, "#9c9c9c") for _, r in B.sort_values("spearman").iterrows()]
items += [(LABEL[m], full.loc[m], COLOR[m]) for m in full.spearman.sort_values().index]
fig, ax = plt.subplots(figsize=(6.3, 2.7))
for y, (n, r, c) in enumerate(items):
    ax.barh(y, r.spearman, height=.58, color=c)
    ax.plot([r.ic_bas, r.ic_haut], [y, y], color=INK, lw=1)
    ax.text(.012, y, fr(r.spearman), va="center", color=INK, weight="semibold")
ax.axvline(top, color=INK, lw=1, ls=(0, (4, 3)))
ax.text(top + .01, -.35, f"accord entre\nexperts : {fr(top)}", color=INK, va="bottom", fontsize=8)
ax.set_yticks(range(len(items)), [i[0] for i in items], color=INK)
ax.set_xlim(0, 1); ax.grid(axis="y", visible=False)
ax.set_xlabel("Corrélation de Spearman avec la moyenne des experts (5 664 paires)")
save(fig, "correlations")

# 2. effet de la précision (sous-ensemble commun aux trois juges)
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5), sharey=True)
for ax, m in zip(axes, ("clip", "beit3", "beit3-legende")):
    d = Js[Js.id == m].set_index("précision").loc[list(PREC)]
    ax.errorbar(range(3), d.spearman, yerr=[d.spearman - d.ic_bas, d.ic_haut - d.spearman],
                fmt="o-", color=COLOR[m], lw=2, ms=7, elinewidth=1, ecolor=SOFT)
    for x, v in enumerate(d.spearman):
        ax.annotate(fr(v, 3), (x, v), (7, 6), textcoords="offset points", color=INK, fontsize=8)
    ax.set_xticks(range(3), PREC.values()); ax.set_title(LABEL[m]); ax.set_xlim(-.3, 2.6)
axes[0].set_ylabel("Spearman avec les experts")
fig.tight_layout(); save(fig, "precision")

# 3. balayage du nombre de bits
W = pd.read_csv(TAB / "balayage_bits.csv")
fig, ax = plt.subplots(figsize=(4.6, 2.8))
ref = W[W.bits == 32].spearman.iloc[0]
ax.axhline(ref, color=INK, lw=1, ls=(0, (4, 3)))
ax.text(4.1, ref + .015, f"FP32 : {fr(ref, 3)}", fontsize=8, ha="right")
bits = [8, 6, 4, 3, 2]
for g, c, mk in (("par groupe de 64", "#0f4a96", "o"), ("par ligne", "#257de0", "s"), ("par tenseur", "#84b9f3", "D")):
    d = W[W["granularité"] == g].set_index("bits").loc[bits]
    ax.plot(range(5), d.spearman, marker=mk, color=c, lw=2, ms=6, label=g)
ax.set_xticks(range(5), [f"{b} bits" for b in bits]); ax.set_ylabel("Spearman avec les experts")
ax.set_ylim(min(-.05, W.spearman.min() - .04), ref + .09)
ax.legend(title="Une échelle", loc="lower left", fontsize=8, title_fontsize=8)
save(fig, "balayage_bits")

# 4. pièges
P = pd.read_csv(TAB / "pieges.csv")
P = P[(P.ensemble == "commun") & (P["précision"] == "fp32")]
fig, ax = plt.subplots(figsize=(6.3, 2.5))
kinds = ["sujet", "couleur", "nombre"]
for k, m in enumerate(COLOR):
    v = [P[(P.id == m) & (P.erreur == e)]["réussite"].iloc[0] * 100 for e in kinds]
    x = np.arange(3) + (k - 1) * .27
    ax.bar(x, v, width=.25, color=COLOR[m], label=LABEL[m])
    for a, b in zip(x, v):
        ax.text(a, b + 1, f"{b:.0f} %", ha="center", fontsize=8)
ax.axhline(50, color=INK, lw=1, ls=(0, (4, 3))); ax.text(2.45, 51, "hasard", fontsize=8, ha="left")
n = P.drop_duplicates("erreur").set_index("erreur").n
ax.set_xticks(range(3), [f"{e} (n = {n[e]})" for e in kinds], color=INK)
ax.set_ylim(0, 108); ax.set_xlim(-.5, 2.75); ax.set_ylabel("Bonne légende préférée (%)"); ax.grid(axis="x", visible=False)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1), fontsize=8)
save(fig, "pieges")

# 5. mémoire
L = pd.read_csv(TAB / "latence_cpu.csv")
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4))
for ax, col, t, f in ((axes[0], "Mo_poids", "Mémoire des poids (Mo)", lambda v: f"{v:.0f}"),
                      (axes[1], None, "Temps par image, 2 cœurs CPU (s)", lambda v: fr(v))):
    for k, m in enumerate(COLOR):
        d = L[L["modèle"] == m].set_index("précision").loc[list(PREC)]
        v = d[col] if col else d.image_s + d.texte_s
        x = np.arange(3) + (k - 1) * .27
        ax.bar(x, v, width=.25, color=COLOR[m], label=LABEL[m])
        for a, b in zip(x, v):
            ax.text(a, b, f(b), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(3), PREC.values()); ax.set_title(t); ax.grid(axis="x", visible=False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.09), fontsize=8)
fig.tight_layout(); save(fig, "memoire_temps")

# 6. notes calibrées
E = pd.read_csv(ROOT / "results/examples/notes_calibrees.csv")
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
E["classe"] = E.human.round().astype(int)
for ax, m in zip(axes, ("clip", "beit3")):
    bp = ax.boxplot([E[E.classe == c][f"note_{m}"] for c in range(1, 5)], widths=.5, showfliers=False,
                    patch_artist=True, medianprops=dict(color=INK, lw=1.5))
    for b in bp["boxes"]:
        b.set(facecolor=COLOR[m], alpha=.75, edgecolor=COLOR[m])
    for w in bp["whiskers"] + bp["caps"]:
        w.set(color=SOFT)
    ax.plot(range(1, 5), range(1, 5), color=INK, lw=1, ls=(0, (4, 3)))
    ax.set_title(LABEL[m]); ax.set_xlabel("Note des experts (arrondie)"); ax.set_ylim(.9, 4.1)
axes[0].set_ylabel("Note du VLM calibrée")
fig.tight_layout(); save(fig, "calibration")

# 7. légendes générées
C = pd.read_csv(ROOT / "results/examples/legendes.csv")
diff = C[(C["BEiT-3 FP32"] != C["BEiT-3 INT4"])].index[:2].tolist()
same = C[(C["BEiT-3 FP32"] == C["BEiT-3 INT4"])].index[:2].tolist()
refs = data.references(cfg)
fig, axes = plt.subplots(1, 4, figsize=(9, 3.6), gridspec_kw=dict(wspace=.28))
for ax, i in zip(axes, same + diff):
    r = C.loc[i]
    im = data.load_image(cfg, r.image); s = min(im.size)
    ax.imshow(im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)))
    ax.axis("off")
    txt = "\n".join(f"{a} : {wrap(t, 27)}" for a, t in (
        ("FP32", r["BEiT-3 FP32"]), ("8 bits", r["BEiT-3 INT8"]), ("4 bits", r["BEiT-3 INT4"]),
        ("Voisin", r["Plus proche voisin (baseline)"]), ("Humain", refs[r.image][0])))
    ax.text(0, -.04, txt, transform=ax.transAxes, va="top", fontsize=6.6, linespacing=1.35)
save(fig, "exemples_legendes")

# 8. désaccords
def pick(d, k=2):
    return d.drop_duplicates("image").head(k)
over, under = pick(E.sort_values("ecart", ascending=False)), pick(E.sort_values("ecart"))
fig, axes = plt.subplots(1, 4, figsize=(9, 2.9), gridspec_kw=dict(wspace=.28))
for ax, (_, r) in zip(axes, pd.concat([over, under]).iterrows()):
    im = data.load_image(cfg, r.image); s = min(im.size)
    ax.imshow(im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)))
    ax.axis("off")
    ax.text(0, -.04, f"BEiT-3 : {fr(r.note_beit3, 1)}  CLIP : {fr(r.note_clip, 1)}  Experts : {fr(r.human, 1)}",
            transform=ax.transAxes, va="top", fontsize=6.6, weight="semibold")
    ax.text(0, -.13, wrap(r.caption, 30), transform=ax.transAxes, va="top", fontsize=7)
save(fig, "exemples_desaccords")

# 9. images générées, scores publiés par TIFA
T = pd.read_csv(TAB / "tifa_images_generees.csv")
nice = {"bleu": "BLEU", "rouge": "ROUGE", "meteor": "METEOR", "spice": "SPICE", "clipscore_vitb32": "CLIPScore ViT-B/32"}
fig, ax = plt.subplots(figsize=(6.3, 2.7))
for y, r in enumerate(T.itertuples()):
    vlm = r.métrique.startswith("tifa_")
    c = "#6a4ce2" if vlm else COLOR["clip"] if r.métrique.startswith("clip") else "#9c9c9c"
    ax.barh(y, r.spearman, height=.6, color=c); ax.plot([r.ic_bas, r.ic_haut], [y, y], color=INK, lw=1)
    ax.text(r.ic_haut + .012, y, fr(r.spearman), va="center")
ax.set_yticks(range(len(T)), [nice.get(m, "Questions-réponses, " + m[5:]) for m in T.métrique], color=INK)
ax.set_xlim(0, 1); ax.grid(axis="y", visible=False); ax.set_xlabel("Spearman avec les notes humaines (800 images générées)")
save(fig, "tifa")
print("figures :", len(list(FIG.glob("*.png"))))
