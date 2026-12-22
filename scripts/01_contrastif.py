"""Calcule les vecteurs image et texte de CLIP et BEiT-3 pour chaque précision.

Les vecteurs sont sauvés dans results/raw/ : toute l'évaluation se refait ensuite en
quelques secondes, sans relancer les modèles.
"""
import argparse
import time

import torch
from common import config

from vlmlegers import data
from vlmlegers.models import compute, load

cfg, raw = config("contrastif")
ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=cfg["models"])
ap.add_argument("--precisions", nargs="+", default=cfg["precisions"])
ap.add_argument("--compute", default=cfg["compute"], choices=["auto", "fp32"])
ap.add_argument("--limit", type=int, help="nombre d'images, pour un essai rapide")
args = ap.parse_args()

images = data.split(cfg, cfg["split"])[: args.limit]
refs = data.references(cfg)
pairs = data.contrast_pairs(cfg, images, cfg["seed"])
texts = sorted({t for i in images for t in refs[i]}
               | set(data.expert_judgments(cfg).caption) | set(data.crowd_judgments(cfg).caption)
               | set(pairs.correct) | set(pairs.wrong))
B = cfg["batch_images"]


def encode(model, names):
    return torch.cat([model.encode_images([data.load_image(cfg, n) for n in names[i:i + B]])
                      for i in range(0, len(names), B)])


for name in args.models:
    for prec in args.precisions:
        suffix = "_calcul-fp32" if args.compute == "fp32" else ""
        out = raw / f"contrastif_{name}_{prec}{suffix}.pt"
        if out.exists():
            continue
        t = time.time()
        model = load(name, prec, models_dir=cfg["models_dir"])
        with compute(args.compute):
            I, T = encode(model, images), model.encode_texts(texts)
        torch.save({"images": images, "I": I, "texts": texts, "T": T}, out)
        print(f"{name} {prec} : {time.time() - t:.0f} s", flush=True)

out = raw / "voisins_clip.pt"
if "clip" in args.models and not out.exists():
    train = data.split(cfg, "train")[: cfg["baseline_train_images"]]
    with compute(args.compute):
        torch.save({"images": train, "I": encode(load("clip"), train)}, out)
    print("baseline plus proche voisin prête")
