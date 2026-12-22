"""Transforme les sorties brutes en tableaux (results/tables/) et en resume.json."""
import json

import numpy as np
import pandas as pd
import torch
from common import ROOT, config

from vlmlegers import data
from vlmlegers.metrics import (bootstrap, calibrate, caption_metrics, correlations,
                               human_ceiling, weighted_kappa)

cfg, raw = config("generatif")
TAB = ROOT / "results/tables"
NAMES = {"clip": "CLIP ViT-B/32", "beit3": "BEiT-3 (cosinus)", "beit3-legende": "BEiT-3 (génératif)"}
PREC = cfg["precisions"]
refs = data.references(cfg)
expert, crowd = data.expert_judgments(cfg), data.crowd_judgments(cfg)
test = data.split(cfg, "test")
pairs = data.contrast_pairs(cfg, test, cfg["seed"])   # mêmes paires que dans 01
summary = {"plafond_humain": human_ceiling(expert), "n_paires": len(expert),
           "n_images": expert.image.nunique()}


# ---------------------------------------------------------------- scores des VLMs
class Contrastive:
    def __init__(self, path):
        d = torch.load(path, weights_only=True)
        self.I, self.T = d["I"], d["T"]
        self.i = {n: k for k, n in enumerate(d["images"])}
        self.t = {n: k for k, n in enumerate(d["texts"])}

    def __call__(self, images, texts):
        a = self.I[[self.i[x] for x in images]]
        return (a * self.T[[self.t[x] for x in texts]]).sum(1).numpy()


judges = {(m, p): Contrastive(raw / f"contrastif_{m}_{p}.pt") for m in ("clip", "beit3") for p in PREC}
gen = {p: {r["image"]: r for r in map(json.loads, open(raw / f"generatif_{p}.jsonl"))} for p in PREC}
common = [i for i in gen["fp32"] if all(i in gen[p] for p in PREC)]
for p in PREC:
    judges["beit3-legende", p] = lambda im, tx, g=gen[p]: np.array(
        [g[i]["scores"].get(t, np.nan) if i in g else np.nan for i, t in zip(im, tx)])
S = {k: j(expert.image, expert.caption) for k, j in judges.items()}
sub = expert.image.isin(common).to_numpy()
h, g = expert.human.to_numpy(), expert.image.to_numpy()
E3 = expert[["e1", "e2", "e3"]].to_numpy()


def row(score, mask, n_boot=1000):
    s, y, gr = score[mask], h[mask], g[mask]
    r = correlations(s, y)
    lo, hi = bootstrap(lambda i: correlations(s[i], y[i])["spearman"], gr, n_boot)
    # variante de la littérature : les trois notes gardées séparément au lieu de la moyenne
    r["kendall_c_3_experts"] = correlations(np.tile(s, 3), E3[mask].T.ravel())["kendall_c"]
    return {**r, "ic_bas": lo, "ic_haut": hi}


# ---------------------------------------------------------------- 1. baselines classiques
classic = caption_metrics(list(expert.caption), [refs[i] for i in expert.image])
all_ = np.ones(len(expert), bool)
rows = [{"méthode": n, **row(classic[n], all_)} for n in ("BLEU-1", "BLEU-4", "ROUGE-L", "CIDEr")]
pd.DataFrame(rows).to_csv(TAB / "baselines.csv", index=False)

# ---------------------------------------------------------------- 2. juges x précisions
folds = np.array([hash_ % 2 for hash_ in pd.factorize(expert.image)[0]])   # moitié/moitié par image


def calibrated(score, mask):
    out = np.full(len(score), np.nan)
    for f in (0, 1):
        tr, te = mask & (folds != f), mask & (folds == f)
        out[te] = calibrate(score[tr], h[tr]).predict(score[te])
    return out


rows, rows_sub = [], []
for (m, p), s in S.items():
    for name, mask, dest in (("complet", all_, rows), ("commun", sub, rows_sub)):
        if name == "complet" and m == "beit3-legende":
            continue
        note = calibrated(s, mask)[mask]
        ref = S[m, "fp32"]
        d = {"modèle": NAMES[m], "id": m, "précision": p, "n": int(mask.sum()), **row(s, mask),
             "accord_fp32": float(np.corrcoef(s[mask], ref[mask])[0, 1]),
             "kappa": float(np.mean([weighted_kappa(note, expert[e][mask]) for e in ("e1", "e2", "e3")])),
             "erreur_moyenne": float(np.abs(note - h[mask]).mean())}
        if p != "fp32":
            y, gr, a, b = h[mask], g[mask], s[mask], ref[mask]
            d["delta"] = correlations(a, y)["spearman"] - correlations(b, y)["spearman"]
            d["delta_bas"], d["delta_haut"] = bootstrap(
                lambda i: correlations(a[i], y[i])["spearman"] - correlations(b[i], y[i])["spearman"], gr)
        if name == "complet":
            sc = judges[m, p](crowd.image, crowd.caption)
            d["spearman_foule"] = correlations(sc, crowd.human)["spearman"]
        dest.append(d)
cal = {}
for (m, p), s in S.items():
    if m != "beit3-legende":                     # calibration finale de la démo : toutes les paires
        c = calibrate(s, h)
        cal[f"{m}_{p}"] = {"x": c.X_thresholds_.round(5).tolist(), "y": c.y_thresholds_.round(4).tolist()}
(ROOT / "results/calibration.json").write_text(json.dumps(cal))
J, Js = pd.DataFrame(rows), pd.DataFrame(rows_sub)
J.to_csv(TAB / "juges.csv", index=False)
Js.to_csv(TAB / "juges_sous_ensemble.csv", index=False)

z = lambda x: (x - np.nanmean(x)) / np.nanstd(x)
summary["ensemble_clip_beit3"] = {p: row(z(S["clip", p]) + z(S["beit3", p]), all_) for p in PREC}
summary["kappa_humain"] = float(np.mean([weighted_kappa(expert[a], expert[b])
                                         for a, b in (("e1", "e2"), ("e1", "e3"), ("e2", "e3"))]))
summary["n_sous_ensemble"] = {"images": len(common), "paires": int(sub.sum())}
f = raw / "contrastif_clip_fp32_calcul-fp32.pt"
if f.exists():
    exact = Contrastive(f)(expert.image, expert.caption)
    summary["controle_calcul"] = {
        "spearman_calcul_fp32": correlations(exact, h)["spearman"],
        "spearman_calcul_auto": correlations(S["clip", "fp32"], h)["spearman"],
        "correlation_scores": float(np.corrcoef(exact, S["clip", "fp32"])[0, 1])}

# ---------------------------------------------------------------- 3. légendes piégées
rows = []
for (m, p), j in judges.items():
    ok = j(pairs.image, pairs.correct), j(pairs.image, pairs.wrong)
    valid = ~np.isnan(ok[0]) & ~np.isnan(ok[1])
    for scope, mk in (("complet", np.ones(len(pairs), bool)), ("commun", pairs.image.isin(common).to_numpy())):
        if scope == "complet" and m == "beit3-legende":
            continue
        for kind in ("couleur", "nombre", "sujet"):
            k = mk & valid & (pairs.kind == kind).to_numpy()
            rows.append({"modèle": NAMES[m], "id": m, "précision": p, "ensemble": scope, "erreur": kind,
                         "n": int(k.sum()), "réussite": float((ok[0][k] > ok[1][k]).mean())})
pd.DataFrame(rows).to_csv(TAB / "pieges.csv", index=False)

# ---------------------------------------------------------------- 4. qualité des légendes
nn_ = torch.load(raw / "voisins_clip.pt", weights_only=True)
clip = judges["clip", "fp32"]
near = (clip.I[[clip.i[i] for i in common]] @ nn_["I"].T).argmax(1).tolist()
captions = {"Plus proche voisin (baseline)": [refs[nn_["images"][k]][0] for k in near],
            **{f"BEiT-3 {p.upper()}": [gen[p][i]["caption"] for i in common] for p in PREC}}
rows = []
for name, caps in captions.items():
    m = caption_metrics(caps, [refs[i] for i in common])
    rows.append({"méthode": name, **m["corpus"], "longueur": np.mean([len(data.tokenize(c)) for c in caps]),
                 "identiques_fp32": np.mean([a == b for a, b in zip(caps, captions["BEiT-3 FP32"])])})
pd.DataFrame(rows).to_csv(TAB / "legendes.csv", index=False)
pd.DataFrame({"image": common, **captions}).to_csv(ROOT / "results/examples/legendes.csv", index=False)

# ---------------------------------------------------------------- 5. désaccords juge / humains
ex = expert.copy()
ex["score_beit3"] = S["beit3", "fp32"]
ex["note_beit3"] = calibrated(S["beit3", "fp32"], all_)
ex["note_clip"] = calibrated(S["clip", "fp32"], all_)
ex["ecart"] = ex.note_beit3 - ex.human
ex.sort_values("ecart").to_csv(ROOT / "results/examples/notes_calibrees.csv", index=False)

# ---------------------------------------------------------------- 6. images générées (TIFA)
tifa = json.load(open(ROOT / "data/tifa_human_annotations_with_scores.json"))
T = pd.DataFrame([{**v, "id": k} for k, v in tifa.items()])
T["generateur"] = [k[len(t) + 1:] for k, t in zip(T.id, T.text_id)]
rows = []
for col in [c for c in T if c in ("bleu", "rouge", "meteor", "spice") or c.startswith(("clipscore", "tifa_"))]:
    s, y = T[col].to_numpy(float), T.human_avg.to_numpy(float)
    lo, hi = bootstrap(lambda i: correlations(s[i], y[i])["spearman"], T.text_id.to_numpy())
    rows.append({"métrique": col, **correlations(s, y), "ic_bas": lo, "ic_haut": hi})
pd.DataFrame(rows).sort_values("spearman").to_csv(TAB / "tifa_images_generees.csv", index=False)
two = T[T.human_scores.map(len) >= 2]
summary["tifa"] = {"n": len(T), "accord_humain_spearman": correlations(
    [x[0] for x in two.human_scores], [x[1] for x in two.human_scores])["spearman"],
    "note_humaine_par_generateur": T.groupby("generateur").human_avg.mean().round(3).to_dict()}

(ROOT / "results/resume.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf8")
print(J.round(3).to_string(), Js.round(3).to_string(), json.dumps(summary, indent=1, ensure_ascii=False), sep="\n\n")
