"""Ablation : le juge génératif confond-il « phrase courante » et « phrase juste » ?

On note chaque légende devant une image grise, qui n'apporte aucune information. En retirant
ce score du score normal, il reste ce que l'image ajoute : log P(t | image) - a · log P(t | gris).
"""
import json

import pandas as pd
from common import ROOT, config
from PIL import Image

from vlmlegers import data
from vlmlegers.metrics import bootstrap, correlations
from vlmlegers.models import compute, load

cfg, raw = config("generatif")
out = raw / "a_priori_fp32.json"
gen = {r["image"]: r["scores"] for r in map(json.loads, open(raw / "generatif_fp32.jsonl"))}
if not out.exists():
    texts = sorted({t for s in gen.values() for t in s})
    m = load(cfg["model"])
    with compute(cfg["compute"]):
        cache = m.encode(Image.new("RGB", (480, 480), (128, 128, 128)))
        prior = [x for i in range(0, len(texts), 8) for x in m.score_texts(texts[i:i + 8], cache=cache).tolist()]
    out.write_text(json.dumps(dict(zip(texts, prior))))
prior = json.loads(out.read_text())
e = data.expert_judgments(cfg)
e = e[e.image.isin(gen)].reset_index(drop=True)
p = data.contrast_pairs(cfg, data.split(cfg, "test"), cfg["seed"])
p = p[p.image.isin(gen)]
s = pd.Series([gen[i][c] for i, c in zip(e.image, e.caption)])
b, h = e.caption.map(prior), e.human
rows = []
for a in (0, .25, .5, .75, 1):
    x = (s - a * b).to_numpy(copy=True); y = h.to_numpy(copy=True)
    lo, hi = bootstrap(lambda i: correlations(x[i], y[i])["spearman"], e.image)
    d = [(gen[r.image][r.correct] - a * prior[r.correct]) > (gen[r.image][r.wrong] - a * prior[r.wrong])
         for r in p.itertuples()]
    rows.append({"a": a, **correlations(x, y), "ic_bas": lo, "ic_haut": hi, "pièges_réussis": sum(d) / len(d)})
rows.append({"a": "a priori seul", **correlations(b, h), "pièges_réussis":
             sum(prior[r.correct] > prior[r.wrong] for r in p.itertuples()) / len(p)})
pd.DataFrame(rows).to_csv(ROOT / "results/tables/a_priori_langue.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string())
