"""Démo interactive : légender une image ou noter une légende, avec choix de la précision.

    python demo/app.py            # http://127.0.0.1:7860
    python demo/app.py --share    # lien public temporaire (Colab)
"""
import argparse
import json
import sys
import time
import traceback
from functools import lru_cache, wraps
from pathlib import Path

import gradio as gr
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vlmlegers.models import compute, load  # noqa: E402
from vlmlegers.quantize import model_bytes  # noqa: E402

PRECISIONS = {"Normale (FP32)": "fp32", "8 bits": "int8", "4 bits": "int4"}
JUDGES = {"CLIP ViT-B/32": "clip", "BEiT-3 Base": "beit3"}
CALIB = json.loads((ROOT / "results/calibration.json").read_text())
judges = lru_cache(maxsize=3)(load)        # les trois précisions d'un juge
captioner = lru_cache(maxsize=1)(load)     # un seul modèle de légende à la fois : il est plus gros
WORDS = ["ne décrit pas l'image", "décrit des aspects mineurs", "décrit presque l'image", "décrit bien l'image"]


def judge(image, text, model, prec):
    m = judges(JUDGES[model], prec)
    t = time.perf_counter()
    with compute():
        a, b = m.encode_images([image]), m.encode_texts([text])
    s = float((a * b).sum())
    dt = time.perf_counter() - t
    c = CALIB[f"{JUDGES[model]}_{prec}"]
    return s, float(np.interp(s, c["x"], c["y"])), dt, model_bytes(m.model) / 1e6


def explain(fn):
    """Affiche la vraie cause d'une panne dans la page, et pas seulement « Erreur »."""
    @wraps(fn)
    def run(*args):
        try:
            return fn(*args)
        except gr.Error:
            raise
        except Exception as e:
            traceback.print_exc()
            raise gr.Error(f"{type(e).__name__} : {e}", duration=None) from e
    return run


def do_caption(image, prec):
    if image is None:
        raise gr.Error("Chargez d'abord une image.", print_exception=False)
    if captioner.cache_info().currsize and prec != do_caption.last:
        captioner.cache_clear()                    # libère l'ancien avant de charger le nouveau
    do_caption.last = prec
    m = captioner("beit3-legende", PRECISIONS[prec])
    t = time.perf_counter()
    with compute():
        text, _ = m.caption(image)
    return text, f"{time.perf_counter() - t:.1f} s".replace(".", ",") + f" · {model_bytes(m.model) / 1e6:.0f} Mo de poids · {prec}"


do_caption.last = None


def do_score(image, text, model):
    if image is None or not (text or "").strip():
        raise gr.Error("Cliquez d'abord sur « Proposer une légende », ou écrivez une phrase en anglais.", print_exception=False)
    rows = []
    for label, prec in PRECISIONS.items():
        s, note, dt, mb = judge(image, text, model, prec)
        rows.append([label, f"{note:.1f} / 4".replace(".", ","), WORDS[int(np.clip(round(note), 1, 4)) - 1],
                     f"{s:.3f}".replace(".", ","), f"{dt:.2f} s".replace(".", ","), f"{mb:.0f} Mo"])
    return rows


with gr.Blocks(title="Petits VLMs : légender et juger") as app:
    gr.Markdown("# Petits VLMs : légender et juger\n"
                "Chargez une image, obtenez une légende, puis demandez au modèle de la noter. "
                "Les modèles comprennent l'anglais.")
    with gr.Row():
        image = gr.Image(type="pil", label="Image", height=380)
        with gr.Column():
            photos = sorted(str(p) for p in (ROOT / "demo/exemples").glob("*.jpg"))
            if photos:
                gr.Examples(photos, image, label="Photos prêtes à l'emploi : cliquez pour en choisir une")
            prec = gr.Radio(list(PRECISIONS), value="8 bits", label="Précision du modèle de légende")
            b1 = gr.Button("Proposer une légende", variant="primary")
            text = gr.Textbox(label="Légende (modifiable, en anglais)", lines=2)
            info = gr.Markdown()
            model = gr.Radio(list(JUDGES), value="BEiT-3 Base", label="Juge")
            b2 = gr.Button("Noter la légende", variant="primary")
    table = gr.Dataframe(headers=["Précision", "Note", "Interprétation", "Score brut", "Temps", "Poids"],
                         label="Notes données par le juge dans les trois précisions", interactive=False)
    gr.Markdown("La note de 1 à 4 est calibrée sur les experts de Flickr8k. Elle mesure l'accord entre "
                "le texte et l'image, pas la beauté de l'image, et le juge est prudent : une légende parfaite obtient souvent 3 plutôt que 4.")
    b1.click(explain(do_caption), [image, prec], [text, info])
    b2.click(explain(do_score), [image, text, model], table)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    app.launch(share=a.share)
