"""Mémoire des poids et temps par image, à lancer seul sur la machine."""
import json
import time

import numpy as np
import pandas as pd
import torch
from common import ROOT, config

from vlmlegers import data
from vlmlegers.models import compute, default_device, load
from vlmlegers.quantize import model_bytes

cfg, _ = config()
images = [data.load_image(cfg, n) for n in data.split(cfg, "test")[:21]]
dev, rows = default_device(), []


def timed(fn):
    if dev == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    if dev == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t


for name in ("clip", "beit3", "beit3-legende"):
    for prec in cfg["precisions"]:
        if dev == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        m, enc, dec = load(name, prec), [], []
        with compute(cfg["compute"]):
            for im in images:                       # la première image sert d'échauffement
                if name == "beit3-legende":
                    cache, a = timed(lambda: m.encode(im))
                    _, b = timed(lambda: m.caption(cache=cache))
                else:
                    _, a = timed(lambda: m.encode_images([im]))
                    _, b = timed(lambda: m.encode_texts(["A dog runs on the grass ."]))
                enc.append(a); dec.append(b)
        rows.append({"modèle": name, "précision": prec, "Mo_poids": model_bytes(m.model) / 1e6,
                     "image_s": np.median(enc[1:]), "texte_s": np.median(dec[1:]),
                     "VRAM_max_Mo": torch.cuda.max_memory_allocated() / 1e6 if dev == "cuda" else np.nan})
        print(rows[-1], flush=True)
        del m
pd.DataFrame(rows).to_csv(ROOT / f"results/tables/latence_{dev}.csv", index=False)
(ROOT / f"results/machine_{dev}.json").write_text(json.dumps(
    {"appareil": torch.cuda.get_device_name() if dev == "cuda" else "CPU, 2 cœurs",
     "torch": torch.__version__}, ensure_ascii=False))
