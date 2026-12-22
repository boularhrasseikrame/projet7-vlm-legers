"""Extension : CLIP et BEiT-3 notent les 800 images générées de TIFA v1.0, comparées aux notes humaines.

Les images (Google Drive des auteurs, lien dans data/README.md) sont à décompresser dans
data/raw/tifa_images/ :  gdown 16y87Wg1mYwPhfZnLeBHi0HH4RiwD3a5K
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from common import ROOT, config
from PIL import Image

from vlmlegers.metrics import bootstrap, correlations
from vlmlegers.models import compute, load

cfg, _ = config()
ap = argparse.ArgumentParser()
ap.add_argument("--images", default="data/raw/tifa_images")
ap.add_argument("--annotations", default="data/tifa_human_annotations_with_scores.json")
args = ap.parse_args()

found = {p.name: p for p in (ROOT / args.images).rglob("*") if p.suffix.lower() in (".jpg", ".png")}
ann = [a for a in json.load(open(ROOT / args.annotations)).values() if Path(a["image_path"]).name in found]
if not ann:
    raise SystemExit(f"Aucune image annotée trouvée dans {args.images} : voir data/README.md")
print(f"{len(ann)} images générées trouvées")
texts, human = [a["text"] for a in ann], np.array([a["human_avg"] for a in ann])
groups, rows = [a["text_id"] for a in ann], []
for name in ("clip", "beit3"):
    for prec in cfg["precisions"]:
        m = load(name, prec)
        with compute(cfg["compute"]):
            T = m.encode_texts(texts)
            s = np.concatenate([(m.encode_images([Image.open(found[Path(a["image_path"]).name]).convert("RGB")
                                                  for a in ann[i:i + 8]]) * T[i:i + 8]).sum(1).numpy()
                                for i in range(0, len(ann), 8)])
        lo, hi = bootstrap(lambda i: correlations(s[i], human[i])["spearman"], groups)
        rows.append({"modèle": name, "précision": prec, "n": len(ann), **correlations(s, human),
                     "ic_bas": lo, "ic_haut": hi})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "results/tables/tifa_nos_juges.csv", index=False)
