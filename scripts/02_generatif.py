"""BEiT-3 génératif : une légende par image et un score pour chaque légende jugée par les experts."""
import argparse
import json
import random
import time

from common import config

from vlmlegers import data
from vlmlegers.models import compute, load

cfg, raw = config("generatif")
ap = argparse.ArgumentParser()
ap.add_argument("--precisions", nargs="+", default=cfg["precisions"])
ap.add_argument("--limit", type=int, default=cfg["n_images"])
args = ap.parse_args()

images = sorted(data.split(cfg, "test"))
random.Random(cfg["seed"]).shuffle(images)
images = images[: args.limit]
expert = data.expert_judgments(cfg).groupby("image").caption.apply(list)
pairs = data.contrast_pairs(cfg, data.split(cfg, "test"), cfg["seed"]).groupby("image")

for prec in args.precisions:
    out = raw / f"generatif_{prec}.jsonl"
    done = {json.loads(l)["image"] for l in open(out)} if out.exists() else set()
    todo = [i for i in images if i not in done]        # reprise possible après coupure
    if not todo:
        continue
    model, t0 = load(cfg["model"], prec, models_dir=cfg["models_dir"]), time.time()
    with open(out, "a") as f, compute(cfg["compute"]):
        for image in todo:
            cache = model.encode(data.load_image(cfg, image))
            cap, _ = model.caption(cache=cache, beams=cfg["beams"], max_len=cfg["max_len"],
                                   length_penalty=cfg["length_penalty"])
            texts = list(expert.get(image, []))
            if image in pairs.groups:
                g = pairs.get_group(image)
                texts += list(g.correct) + list(g.wrong)
            texts = list(dict.fromkeys(texts))
            scores = model.score_texts(texts, cache=cache).tolist() if texts else []
            f.write(json.dumps({"image": image, "caption": cap,
                                "scores": dict(zip(texts, scores))}) + "\n")
            f.flush()
    print(f"{prec} : {len(todo)} images en {time.time() - t0:.0f} s", flush=True)
