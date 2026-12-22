"""Point d'entrée unique pour charger un modèle : load("clip" | "beit3" | "beit3-legende", précision)."""
from __future__ import annotations

import torch

from .data import ROOT

FILES = {"clip": "clip_vit_b32_laion400m.pth",
         "beit3": "beit3_base_patch16_384_coco_retrieval.pth",
         "beit3-legende": "beit3_base_patch16_480_coco_captioning.pth"}


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load(name: str, precision: str = "fp32", device: str | None = None, models_dir="models"):
    from .beit3 import Beit3Captioner, Beit3Matcher
    from .clip_judge import ClipMatcher
    device, folder = device or default_device(), ROOT / models_dir
    if device == "cpu":
        _keep_memory()
    path = folder / FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} absent : lancer `python data/download.py`")
    if name == "clip":
        return ClipMatcher(path, precision, device)
    cls = Beit3Matcher if name == "beit3" else Beit3Captioner
    return cls(path, folder / "beit3.spm", precision, device)


def compute(mode: str = "auto", device: str | None = None):
    """Type utilisé pendant les calculs, identique pour les trois précisions de poids.

    « fp32 » : calcul exact ; « auto » : BF16 si le processeur ou le GPU le gère, FP16 sur
    les GPU plus anciens (T4), FP32 sinon. Seul le stockage des poids varie donc entre les
    configurations comparées.
    """
    device = device or default_device()
    if mode == "fp32":
        return torch.autocast(device, enabled=False)
    if device == "cuda":
        ok = torch.cuda.is_bf16_supported(including_emulation=False)
        return torch.autocast("cuda", torch.bfloat16 if ok else torch.float16)
    ok = "avx512_bf16" in _cpu_flags()
    return torch.autocast("cpu", torch.bfloat16, enabled=ok)


def _cpu_flags() -> str:
    try:
        return open("/proc/cpuinfo").read()
    except OSError:
        return ""


def _keep_memory():
    """CPU, Linux : garde la mémoire libérée au lieu de la rendre au système à chaque couche.

    La déquantification alloue de gros tampons à chaque passage ; ce réglage de glibc évite
    de payer leur réinitialisation. Sans effet sur les résultats.
    """
    import ctypes
    import gc
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(-4, 0)                 # M_MMAP_MAX : pas de mmap par allocation
        libc.mallopt(-1, 2**31 - 1)         # M_TRIM_THRESHOLD
        gc.collect()
        libc.malloc_trim(0)                 # rend la mémoire du modèle précédent avant d'en charger un autre
    except (OSError, AttributeError):
        pass
