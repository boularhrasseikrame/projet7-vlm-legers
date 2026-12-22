"""Teste la démo sans navigateur et écrit chaque étape.  python demo/test_rapide.py [photo.jpg]"""
import os
import platform
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo")]
MODELS = {"beit3.spm": 1, "beit3_base_patch16_384_coco_retrieval.pth": 445,
          "beit3_base_patch16_480_coco_captioning.pth": 541, "clip_vit_b32_laion400m.pth": 605}


def main():
    print("1. Python", platform.python_version(), "|", platform.system(), "|", os.cpu_count(), "coeurs")
    print("   Dossier :", ascii(str(ROOT)))
    print("2. Fichiers des modeles")
    ok = True
    for name, mb in MODELS.items():
        p = ROOT / "models" / name
        size = p.stat().st_size / 1e6 if p.exists() else 0
        good = size > .95 * mb
        ok &= good
        print(f"   {'OK      ' if good else 'MANQUANT'} {name} ({size:.0f} Mo, attendu {mb})")
    if not ok:
        print("   -> lancer : python data/download.py --only models")
        return 1
    print("3. Chargement des bibliotheques (peut prendre une minute)...", flush=True)
    import torch
    from PIL import Image
    from app import do_caption, do_score
    print("   OK, torch", torch.__version__)
    photos = sorted((ROOT / "demo/exemples").glob("*.jpg"))
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else photos[0] if photos else None
    image = Image.open(path).convert("RGB") if path else Image.new("RGB", (400, 300), "green")
    print("4. Photo :", ascii(path.name) if path else "image verte de secours", image.size)
    print("5. Legende en 8 bits (peut prendre une minute)...", flush=True)
    text, info = do_caption(image, "8 bits")
    print("   OK :", text, "|", info.split(" ·")[0])
    print("6. Notes du juge...", flush=True)
    for r in do_score(image, text, "BEiT-3 Base"):
        print("   ", r[0], ":", r[1])
    print("TOUT FONCTIONNE. Lancer maintenant : python demo/app.py")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        print("ECHEC : envoyer une capture de ce texte.")
        sys.exit(1)
