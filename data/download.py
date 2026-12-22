"""Télécharge et vérifie (SHA-256) les données et les poids. Environ 3,2 Go au total.

    python data/download.py                 # données + modèles
    python data/download.py --only data     # Flickr8k seulement (1,1 Go)
    python data/download.py --only models   # poids de CLIP et BEiT-3
"""
import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
RAW, MODELS = ROOT / "data/raw", ROOT / "models"
F8K = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/"
B3 = "https://github.com/addf400/files/releases/download/beit3/"
CLIP = ("https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/"
        "vit_b_32-quickgelu-laion400m_e32-46683a32.pt")
SHA = {
    "Flickr8k_Dataset.zip": "61e4b111d32b24a55b69dafd91f4c3aec07391b7b9217face15dd35d517fe6de",
    "Flickr8k_text.zip": "4992ddc8110e9aa49da5bf698522b0c8f11c448814a488584ee6bf040e5137e7",
    "beit3.spm": "6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4",
    "beit3_base_patch16_384_coco_retrieval.pth": "df39666a88508ccd356567616582bc62cd56fa86ad6a8f8e50471b35217c8629",
    "beit3_base_patch16_480_coco_captioning.pth": "af26b01402cc48fb7ac2edac61869e553e54523e52282a30a56b62ac16386b84",
    "vit_b_32-quickgelu-laion400m_e32-46683a32.pt": "46683a32721d5c68911153698992361285d20ca690bb4f317c11e45c03d798fa",
}


def fetch(url, folder):
    dest = folder / url.split("/")[-1]
    folder.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        if not dest.exists():
            print("téléchargement :", dest.name, flush=True)
            with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        with open(dest, "rb") as f:
            ok = hashlib.file_digest(f, "sha256").hexdigest() == SHA[dest.name]
        if ok:
            return dest
        dest.unlink()                                  # fichier tronqué : on recommence
    raise RuntimeError(f"{dest.name} : empreinte SHA-256 incorrecte après 3 essais")


def data():
    if not (RAW / "Flicker8k_Dataset").exists():
        z = fetch(F8K + "Flickr8k_Dataset.zip", RAW)
        zipfile.ZipFile(z).extractall(RAW); z.unlink()
    if not (RAW / "text").exists():
        z = fetch(F8K + "Flickr8k_text.zip", RAW)
        zipfile.ZipFile(z).extractall(RAW / "text"); z.unlink()


def models():
    for f in ("beit3.spm", "beit3_base_patch16_384_coco_retrieval.pth",
              "beit3_base_patch16_480_coco_captioning.pth"):
        fetch(B3 + f, MODELS)
    out = MODELS / "clip_vit_b32_laion400m.pth"
    if not out.exists():
        # ancien format pickle : chargé une seule fois, après vérification de l'empreinte
        p = fetch(CLIP, MODELS)
        s = torch.load(p, map_location="cpu", weights_only=False)
        s = s.get("state_dict", s)
        torch.save({k.removeprefix("module."): v for k, v in s.items()}, out)
        p.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["data", "models"])
    a = ap.parse_args()
    if a.only != "models":
        data()
    if a.only != "data":
        models()
    print("Tout est prêt.")
