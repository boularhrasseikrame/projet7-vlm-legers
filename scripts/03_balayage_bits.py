"""Jusqu'où descendre ? Bits x granularité des échelles, sur CLIP et les 5 664 paires d'experts."""
import numpy as np
import pandas as pd
import torch
from common import ROOT, config

from vlmlegers import data, quantize
from vlmlegers.metrics import correlations
from vlmlegers.models import load

cfg, raw = config("quantification")
df = data.expert_judgments(cfg)
images, texts = sorted(df.image.unique()), sorted(df.caption.unique())
ii = df.image.map({n: k for k, n in enumerate(images)}).to_numpy(copy=True)
ti = df.caption.map({n: k for k, n in enumerate(texts)}).to_numpy(copy=True)
HUMAN = df.human.to_numpy(copy=True)
pixels = None
rows, ref = [], None
runs = [("fp32", 32, None)] + [(g, b, v) for g, v in cfg["granularities"].items() for b in cfg["bits"]]
for gran, bits, group in runs:
    m = load(cfg["model"], models_dir=cfg["models_dir"])
    if pixels is None:
        pixels = [torch.stack([m.transform(data.load_image(cfg, n)) for n in images[i:i + 50]])
                  for i in range(0, len(images), 50)]
    if bits < 32:
        quantize.quantize_model(m.model, bits, group)
    with torch.inference_mode():
        I = torch.cat([torch.nn.functional.normalize(m.model.encode_image(p.to(m.device)).float(), dim=-1).cpu()
                       for p in pixels])
    s = (I[ii] * m.encode_texts(texts)[ti]).sum(1).numpy()
    ref = s if ref is None else ref
    rows.append({"granularité": gran, "bits": bits, "Mo": quantize.model_bytes(m.model) / 1e6,
                 **correlations(s, HUMAN), "accord_fp32": np.corrcoef(s, ref)[0, 1]})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "results/tables/balayage_bits.csv", index=False)
