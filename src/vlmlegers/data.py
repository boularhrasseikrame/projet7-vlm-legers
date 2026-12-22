"""Lecture de Flickr8k et de ses jugements humains."""
from __future__ import annotations

import random
import re
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def paths(cfg):
    return ROOT / cfg["images_dir"], ROOT / cfg["text_dir"]


def load_image(cfg, name) -> Image.Image:
    return Image.open(paths(cfg)[0] / name).convert("RGB")


def references(cfg) -> dict[str, list[str]]:
    """image -> cinq légendes humaines, dans l'ordre #0 à #4."""
    refs: dict[str, list[str]] = {}
    for line in (paths(cfg)[1] / "Flickr8k.token.txt").read_text("utf8").splitlines():
        key, text = line.split("\t")
        refs.setdefault(key.split("#")[0], []).append(text.strip())
    return refs


def split(cfg, name) -> list[str]:
    return (paths(cfg)[1] / f"Flickr_8k.{name}Images.txt").read_text().split()


def expert_judgments(cfg) -> pd.DataFrame:
    """5 664 paires (image, légende) notées de 1 à 4 par trois experts.

    Les 158 paires où la légende a été écrite pour l'image elle-même sont retirées, comme
    dans la littérature (Hessel et al., 2021), car elles figurent dans les références.
    """
    refs = references(cfg)
    rows = []
    for line in (paths(cfg)[1] / "ExpertAnnotations.txt").read_text().splitlines():
        image, cap, a, b, c = line.split()
        src, k = cap.split("#")
        if src != image:
            rows.append((image, refs[src][int(k)], int(a), int(b), int(c)))
    df = pd.DataFrame(rows, columns=["image", "caption", "e1", "e2", "e3"])
    df["human"] = df[["e1", "e2", "e3"]].mean(axis=1)
    return df


def crowd_judgments(cfg) -> pd.DataFrame:
    """Jugements CrowdFlower : proportion de « oui, la légende décrit l'image »."""
    refs = references(cfg)
    rows = []
    for line in (paths(cfg)[1] / "CrowdFlowerAnnotations.txt").read_text().splitlines():
        image, cap, pct, *_ = line.split()
        src, k = cap.split("#")
        if src != image:
            rows.append((image, refs[src][int(k)], float(pct)))
    return pd.DataFrame(rows, columns=["image", "caption", "human"])


COLORS = ["red", "blue", "green", "yellow", "white", "black", "brown", "orange", "pink", "purple"]
NUMBERS = {"two": "four", "three": "five", "four": "two", "five": "two"}
SUBJECTS = {"man": "woman", "woman": "man", "boy": "girl", "girl": "boy", "men": "women",
            "women": "men", "dog": "cat", "dogs": "cats"}


def contrast_pairs(cfg, images, seed=0) -> pd.DataFrame:
    """Légendes justes / légendes piégées qui ne diffèrent que par un seul mot.

    Trois types d'erreur : couleur, nombre, sujet. Un exemple au plus par type et image.
    """
    rng, refs, rows = random.Random(seed), references(cfg), []
    for image in images:
        for kind in ("couleur", "nombre", "sujet"):
            for ref in refs[image]:
                words = ref.split()
                low = [w.lower() for w in words]
                pool = {"couleur": COLORS, "nombre": NUMBERS, "sujet": SUBJECTS}[kind]
                hit = [i for i, w in enumerate(low) if w in pool]
                if not hit:
                    continue
                i = hit[0]
                if kind == "couleur":
                    present = " ".join(refs[image]).lower()
                    new = rng.choice([c for c in COLORS if c not in present])
                else:
                    new = pool[low[i]]
                wrong = words.copy()
                wrong[i] = new.capitalize() if words[i][0].isupper() else new
                rows.append((image, kind, ref, " ".join(wrong)))
                break
    return pd.DataFrame(rows, columns=["image", "kind", "correct", "wrong"])


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())
