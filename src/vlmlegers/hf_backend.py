"""Extension GPU : SmolVLM (Hugging Face) quantifié avec bitsandbytes.

Même interface que les autres juges : `caption(image)` et `score_texts(textes, image)`.
Le score est P(oui) / (P(oui) + P(non)) sur le premier mot de la réponse du modèle.
"""
from __future__ import annotations

import torch

MODELS = {"smolvlm-256m": "HuggingFaceTB/SmolVLM-256M-Instruct",
          "smolvlm-500m": "HuggingFaceTB/SmolVLM-500M-Instruct"}
QUESTION = ('Caption: "{}"\nDoes this caption accurately describe the image? '
            "Answer with yes or no only.")


class HFJudge:
    def __init__(self, name="smolvlm-500m", precision="fp32", device="cuda", model=None, processor=None):
        if model is None:
            from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
            repo = MODELS.get(name, name)
            half = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
            kw = {"fp32": dict(dtype=torch.float32),
                  "int8": dict(quantization_config=BitsAndBytesConfig(load_in_8bit=True)),
                  "int4": dict(quantization_config=BitsAndBytesConfig(
                      load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=half),
                      dtype=half)}[precision]
            processor = AutoProcessor.from_pretrained(repo)
            model = AutoModelForImageTextToText.from_pretrained(repo, device_map=device, **kw)
        self.model, self.proc = model.eval(), processor
        tok = processor.tokenizer
        first = lambda words: sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})
        self.yes, self.no = first(["Yes", "yes", " Yes", " yes"]), first(["No", "no", " No", " no"])
        # un même jeton initial (l'espace, par exemple) ne doit pas compter des deux côtés
        both = set(self.yes) & set(self.no)
        self.yes = [i for i in self.yes if i not in both]
        self.no = [i for i in self.no if i not in both]

    def _inputs(self, image, text):
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = self.proc.apply_chat_template(chat, add_generation_prompt=True)
        x = self.proc(text=prompt, images=[image], return_tensors="pt").to(self.model.device)
        if "pixel_values" in x:
            x["pixel_values"] = x["pixel_values"].to(self.model.dtype)
        return x

    @torch.inference_mode()
    def caption(self, image, max_new_tokens=40):
        x = self._inputs(image, "Describe this image in one short sentence.")
        y = self.model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    @torch.inference_mode()
    def score_texts(self, texts, image):
        out = []
        for t in texts:
            p = self.model(**self._inputs(image, QUESTION.format(t))).logits[0, -1].float().softmax(-1)
            yes, no = p[self.yes].sum(), p[self.no].sum()
            out.append(float(yes / (yes + no).clamp(min=1e-12)))
        return out
