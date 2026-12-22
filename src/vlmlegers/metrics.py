"""Métriques de légendes, corrélations avec les humains et intervalles de confiance."""
from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import cohen_kappa_score

from .data import tokenize


def caption_metrics(candidates: list[str], refs: list[list[str]]) -> dict[str, np.ndarray]:
    """BLEU-1, BLEU-4, ROUGE-L et CIDEr par phrase (découpage simple, sans Java)."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    norm = lambda s: " ".join(tokenize(s)) or "vide"
    res = {i: [norm(c)] for i, c in enumerate(candidates)}
    gts = {i: [norm(r) for r in rs] for i, rs in enumerate(refs)}
    corpus, per = Bleu(4).compute_score(gts, res, verbose=0)
    _, rouge = Rouge().compute_score(gts, res)
    _, cider = Cider().compute_score(gts, res)
    out = {"BLEU-1": np.array(per[0]), "BLEU-4": np.array(per[3]),
           "ROUGE-L": np.array(rouge), "CIDEr": np.array(cider)}
    out["corpus"] = {"BLEU-1": corpus[0], "BLEU-4": corpus[3],
                     "ROUGE-L": float(np.mean(rouge)), "CIDEr": float(np.mean(cider))}
    return out


def correlations(score, human) -> dict[str, float]:
    return {"spearman": float(spearmanr(score, human).statistic),
            "kendall_c": float(kendalltau(score, human, variant="c").statistic)}


def bootstrap(fn, groups, n=1000, seed=0):
    """Intervalle à 95 % en rééchantillonnant les images (et non les paires, qui sont
    dépendantes à l'intérieur d'une même image). fn reçoit un tableau d'indices."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    by = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    vals = [fn(np.concatenate([by[j] for j in rng.integers(0, len(by), len(by))]))
            for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def human_ceiling(df) -> dict[str, float]:
    """Chaque expert contre la moyenne des deux autres : niveau d'accord entre humains."""
    e = df[["e1", "e2", "e3"]].to_numpy()
    out = [correlations(e[:, i], np.delete(e, i, 1).mean(1)) for i in range(3)]
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}


def calibrate(score, human):
    """Transforme un score brut en note de 1 à 4 (régression isotonique croissante)."""
    return IsotonicRegression(y_min=1, y_max=4, out_of_bounds="clip").fit(score, human)


def weighted_kappa(a, b) -> float:
    r = lambda x: np.rint(np.asarray(x, float)).astype(int)
    return float(cohen_kappa_score(r(a), r(b), labels=[1, 2, 3, 4], weights="quadratic"))
