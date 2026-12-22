"""Extension GPU (Colab / Kaggle) : SmolVLM en FP32, 8 bits et 4 bits avec bitsandbytes.

Évalue exactement les mêmes images que 02_generatif.py. Résultats dans
results/tables/smolvlm.csv ; reprise possible après coupure de session.
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from common import ROOT, config

from vlmlegers import data
from vlmlegers.hf_backend import MODELS, HFJudge
from vlmlegers.metrics import bootstrap, caption_metrics, correlations

cfg, raw = config("generatif")
ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=list(MODELS))
ap.add_argument("--precisions", nargs="+", default=cfg["precisions"])
ap.add_argument("--limit", type=int, default=cfg["n_images"])
args = ap.parse_args()

images = sorted(data.split(cfg, "test"))
random.Random(cfg["seed"]).shuffle(images)
images = images[: args.limit]
refs, expert = data.references(cfg), data.expert_judgments(cfg)
rows = []
for name in args.models:
    for prec in args.precisions:
        out = raw / f"{name}_{prec}.jsonl"
        done = {r["image"]: r for r in map(json.loads, open(out))} if out.exists() else {}
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        judge = HFJudge(name, prec)
        with open(out, "a") as f:
            for im in images:
                if im in done:
                    continue
                pic, t = data.load_image(cfg, im), time.perf_counter()
                cap = judge.caption(pic)
                dt = time.perf_counter() - t
                texts = list(expert[expert.image == im].caption)
                done[im] = {"image": im, "caption": cap, "s": dt,
                            "scores": dict(zip(texts, judge.score_texts(texts, pic)))}
                f.write(json.dumps(done[im]) + "\n"); f.flush()
        e = expert[expert.image.isin(images)].reset_index(drop=True)
        s, h = np.array([done[i]["scores"][c] for i, c in zip(e.image, e.caption)]), e.human.to_numpy()
        lo, hi = bootstrap(lambda i: correlations(s[i], h[i])["spearman"], e.image)
        cm = caption_metrics([done[i]["caption"] for i in images], [refs[i] for i in images])["corpus"]
        rows.append({"modèle": name, "précision": prec, **correlations(s, h), "ic_bas": lo, "ic_haut": hi, **cm,
                     "Mo_poids": judge.model.get_memory_footprint() / 1e6,
                     "VRAM_max_Mo": torch.cuda.max_memory_allocated() / 1e6,
                     "légende_s": np.median([done[i]["s"] for i in images])})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "results/tables/smolvlm.csv", index=False)
        del judge
