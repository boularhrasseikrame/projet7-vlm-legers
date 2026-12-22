"""BEiT-3 Base (Wang et al., 2022) : tête « légende » et tête « appariement image-texte ».

Réimplémentation compacte, pour l'inférence seulement, de l'architecture publiée par
Microsoft (torchscale / unilm, licence MIT). Les noms de couches suivent les poids
officiels, publiés sur les releases GitHub `addf400/files` que référence unilm/beit3.

Chaque couche possède deux jeux de poids (« multiway ») : A pour l'image, B pour le texte.
"""
from __future__ import annotations

from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

from .quantize import apply_precision

CLS, PAD, SEP, UNK = 0, 1, 2, 3
DIM, HEADS, LAYERS, VOCAB = 768, 12, 12, 64010


class Beit3Tokenizer:
    """Même numérotation que XLMRobertaTokenizer, sans dépendre de transformers."""

    def __init__(self, path):
        # lu par Python puis transmis en mémoire : sous Windows, SentencePiece n'ouvre pas
        # toujours un fichier dont le chemin contient un accent
        self.sp = spm.SentencePieceProcessor(model_proto=Path(path).read_bytes())
        self.mask = self.sp.get_piece_size() + 1

    def encode(self, text: str, max_len: int = 64) -> list[int]:
        ids = [i + 1 if i else UNK for i in self.sp.encode(text)]
        return [CLS] + ids[: max_len - 2] + [SEP]

    def decode(self, ids) -> str:
        n = self.sp.get_piece_size()
        return self.sp.decode([int(i) - 1 for i in ids if UNK < int(i) <= n]).strip()


# --------------------------------------------------------------------------- architecture
def multiway(make):
    return nn.ModuleDict({"A": make(), "B": make()})


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
            setattr(self, n, multiway(lambda: nn.Linear(DIM, DIM)))
        self.inner_attn_ln = multiway(lambda: nn.LayerNorm(DIM))

    def forward(self, x, way, mask=None, past=None):
        b, n, _ = x.shape
        q, k, v = (getattr(self, p)[way](x).view(b, n, HEADS, -1).transpose(1, 2)
                   for p in ("q_proj", "k_proj", "v_proj"))
        new = (k, v)
        if past is not None:
            k = torch.cat([past[0].expand(b, -1, -1, -1), k], 2)
            v = torch.cat([past[1].expand(b, -1, -1, -1), v], 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(b, n, DIM)
        return self.out_proj[way](self.inner_attn_ln[way](y)), new


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)
        self.ffn_layernorm = nn.LayerNorm(4 * DIM)

    def forward(self, x):
        return self.fc2(self.ffn_layernorm(F.gelu(self.fc1(x))))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.self_attn_layer_norm = multiway(lambda: nn.LayerNorm(DIM))
        self.final_layer_norm = multiway(lambda: nn.LayerNorm(DIM))
        self.ffn = multiway(FeedForward)

    def forward(self, x, way, mask=None, past=None):
        y, new = self.self_attn(self.self_attn_layer_norm[way](x), way, mask, past)
        x = x + y
        return x + self.ffn[way](self.final_layer_norm[way](x)), new


class Encoder(nn.Module):
    def __init__(self, n_img):
        super().__init__()
        # comme dans fairseq, les positions commencent à 2
        self.embed_positions = nn.ModuleDict(
            {"A": nn.Embedding(n_img + 2, DIM), "B": nn.Embedding(1024, DIM)})
        self.layers = nn.ModuleList(Layer() for _ in range(LAYERS))
        self.layer_norm = multiway(lambda: nn.LayerNorm(DIM))


class VisionEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, DIM, 16, 16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, DIM))


class BEiT3(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.n_img = (size // 16) ** 2 + 1
        self.text_embed = nn.Embedding(VOCAB, DIM)
        self.vision_embed = VisionEmbed()
        self.encoder = Encoder(self.n_img)

    def _run(self, x, way, mask=None, past=None):
        cache = []
        for i, layer in enumerate(self.encoder.layers):
            x, kv = layer(x, way, mask, None if past is None else past[i])
            cache.append(kv)
        return self.encoder.layer_norm[way](x), cache

    def image(self, pixels):
        v = self.vision_embed
        x = v.proj(pixels).flatten(2).transpose(1, 2)
        x = torch.cat([v.cls_token.expand(len(x), -1, -1), x], 1)
        pos = torch.arange(2, self.n_img + 2, device=x.device)
        return self._run(x + self.encoder.embed_positions["A"](pos), "A")

    def text(self, ids, positions, mask=None, past=None):
        x = self.text_embed(ids) + self.encoder.embed_positions["B"](positions + 2)
        return self._run(x, "B", mask, past)


# -------------------------------------------------------------------------------- outils
def _transform(size):
    return T.Compose([
        T.Lambda(lambda im: im.convert("RGB")),
        T.Resize((size, size), T.InterpolationMode.BICUBIC), T.ToTensor(),
        T.Normalize((0.5,) * 3, (0.5,) * 3)])


def _load(model, path, precision, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k: v.float() for k, v in state.get("model", state).items()}
    model.load_state_dict(state)          # strict : toute clé manquante est une erreur
    return apply_precision(model.eval().requires_grad_(False), precision).to(device)


# ------------------------------------------------------------------------ juge contrastif
class _Retrieval(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.beit3 = BEiT3(size)
        self.language_head = nn.Linear(DIM, DIM, bias=False)
        self.vision_head = nn.Linear(DIM, DIM, bias=False)
        self.logit_scale = nn.Parameter(torch.ones([]))


class Beit3Matcher:
    """Juge contrastif : cosinus entre l'image et le texte."""
    name, size = "beit3", 384

    def __init__(self, weights, spm_path, precision="fp32", device="cpu"):
        self.device, self.tok = device, Beit3Tokenizer(spm_path)
        self.transform = _transform(self.size)
        self.model = _load(_Retrieval(self.size), weights, precision, device)

    @torch.inference_mode()
    def encode_images(self, images):
        x = torch.stack([self.transform(i) for i in images]).to(self.device)
        out, _ = self.model.beit3.image(x)
        return F.normalize(self.model.vision_head(out[:, 0]).float(), dim=-1).cpu()

    @torch.inference_mode()
    def encode_texts(self, texts, batch=64):
        res = []
        for i in range(0, len(texts), batch):
            ids = [self.tok.encode(t) for t in texts[i:i + batch]]
            n = max(map(len, ids))
            x = torch.tensor([s + [PAD] * (n - len(s)) for s in ids], device=self.device)
            pos = torch.arange(n, device=self.device)
            out, _ = self.model.beit3.text(x, pos, mask=(x != PAD)[:, None, None])
            res.append(F.normalize(self.model.language_head(out[:, 0]).float(), dim=-1).cpu())
        return torch.cat(res)


# ------------------------------------------------------------------------- juge génératif
class _Captioner(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.beit3 = BEiT3(size)
        self.mlm_head = nn.Linear(DIM, VOCAB)


class Beit3Captioner:
    """Génère une légende et calcule aussi log P(légende | image).

    BEiT-3 prédit le mot suivant en remplissant un jeton [MASK] placé après le préfixe.
    L'image ne voit jamais le texte : elle est encodée une seule fois, et ses clés et
    valeurs sont partagées par tous les faisceaux et toutes les légendes à noter.
    """
    name, size = "beit3", 480

    def __init__(self, weights, spm_path, precision="fp32", device="cpu"):
        self.device, self.tok = device, Beit3Tokenizer(spm_path)
        self.transform = _transform(self.size)
        self.model = _load(_Captioner(self.size), weights, precision, device)

    @torch.inference_mode()
    def encode(self, image):
        """Cache (clés, valeurs) de l'image pour les 12 couches."""
        return self.model.beit3.image(self.transform(image)[None].to(self.device))[1]

    @torch.inference_mode()
    def caption(self, image=None, cache=None, beams=3, max_len=30, length_penalty=0.6):
        """Recherche par faisceaux. Renvoie (légende, score).

        Les B faisceaux sont rangés bout à bout dans une seule séquence, séparés par le
        masque d'attention : le cache des 900 patches n'est ainsi jamais dupliqué.
        """
        dev, img = self.device, cache or self.encode(image)
        n_img = img[0][0].shape[2]
        words = None                                   # par couche : (k, v) [B, têtes, t, d]
        seqs, scores, done = [[CLS]], torch.zeros(1, device=dev), []
        for t in range(max_len):
            B = len(seqs)
            # par faisceau : le dernier mot (qui ne voit pas le [MASK]) puis un [MASK]
            ids = torch.tensor([[x for s in seqs for x in (s[-1], self.tok.mask)]], device=dev)
            pos = torch.tensor([t, t + 1] * B, device=dev)
            own = torch.eye(B, dtype=torch.bool, device=dev)
            pair = torch.tensor([[True, False], [True, True]], device=dev)
            mask = torch.cat([
                torch.ones(2 * B, n_img, dtype=torch.bool, device=dev),
                own.repeat_interleave(2, 0).repeat_interleave(t, 1),
                torch.kron(own, pair)], 1)
            past = img if t == 0 else [
                tuple(torch.cat([p, w.transpose(0, 1).flatten(1, 2)[None]], 2)
                      for p, w in zip(i, ws)) for i, ws in zip(img, words)]
            out, new = self.model.beit3.text(ids, pos, mask, past)
            logp = F.log_softmax(self.model.mlm_head(out[0, 1::2]).float(), -1) + scores[:, None]
            best = logp.view(-1).topk(2 * beams)
            seqs_n, parents, sc = [], [], []
            for v, i in zip(best.values.tolist(), best.indices.tolist()):
                b, w = divmod(i, VOCAB)
                if w == SEP:
                    done.append((v / (len(seqs[b]) ** length_penalty), seqs[b]))
                elif len(seqs_n) < beams:
                    seqs_n.append(seqs[b] + [w]); parents.append(b); sc.append(v)
            if len(done) >= beams:
                break
            idx = torch.tensor(parents, device=dev)
            step = [tuple(x[0, :, 0::2].transpose(0, 1)[:, :, None] for x in kv) for kv in new]
            words = [tuple((s if words is None else torch.cat([words[l][j], s], 2))[idx]
                           for j, s in enumerate(kv)) for l, kv in enumerate(step)]
            seqs, scores = seqs_n, torch.tensor(sc, device=dev)
        if not done:
            done = [(float(s) / len(q) ** length_penalty, q) for s, q in zip(scores, seqs)]
        score, seq = max(done, key=lambda d: d[0])
        return self.tok.decode(seq), score

    @torch.inference_mode()
    def score_texts(self, texts, image=None, cache=None):
        """Log-probabilité moyenne par jeton de chaque légende sachant l'image.

        Un seul passage : les n mots (masque causal) sont suivis de n jetons [MASK], le
        t-ième étant placé à la position t+1 et ne voyant que les mots 0..t et lui-même.
        """
        dev, past = self.device, cache or self.encode(image)
        seqs = [self.tok.encode(t) for t in texts]
        n = max(map(len, seqs)) - 1
        words = torch.full((len(seqs), n), PAD, device=dev)
        target = torch.full((len(seqs), n), PAD, device=dev)
        for i, s in enumerate(seqs):
            words[i, :len(s) - 1] = torch.tensor(s[:-1], device=dev)
            target[i, :len(s) - 1] = torch.tensor(s[1:], device=dev)
        ids = torch.cat([words, torch.full_like(words, self.tok.mask)], 1)
        pos = torch.cat([torch.arange(n), torch.arange(1, n + 1)]).to(dev)
        tri = torch.tril(torch.ones(n, n, dtype=torch.bool))
        text = torch.cat([torch.cat([tri, torch.zeros(n, n, dtype=torch.bool)], 1),
                          torch.cat([tri, torch.eye(n, dtype=torch.bool)], 1)], 0)
        mask = torch.cat([torch.ones(2 * n, past[0][0].shape[2], dtype=torch.bool), text], 1).to(dev)
        out, _ = self.model.beit3.text(ids, pos, mask, past)
        keep = target != PAD
        logp = F.log_softmax(self.model.mlm_head(out[:, n:][keep]).float(), -1)
        lp = torch.zeros(target.shape, device=dev)
        lp[keep] = logp.gather(1, target[keep][:, None])[:, 0]
        return (lp.sum(1) / keep.sum(1)).cpu()
