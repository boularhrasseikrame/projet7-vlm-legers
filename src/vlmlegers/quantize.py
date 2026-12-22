"""Quantification « poids seulement » (weight-only) écrite de zéro en PyTorch.

Principe : chaque poids w est remplacé par un petit entier q et une échelle s partagée
par un groupe de poids voisins, w ≈ s · q. Les entiers sont stockés en mémoire
(8 bits, ou deux valeurs de 4 bits par octet) et la matrice n'est reconstruite qu'au
moment du calcul. Le code est identique sur CPU et GPU et ne dépend d'aucune
bibliothèque externe (voir `hf_backend.py` pour la variante bitsandbytes).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_tensor(w: torch.Tensor, bits: int, group_size: int | None):
    """Quantification symétrique d'une matrice (lignes, colonnes).

    group_size = None : une échelle par ligne (« par canal ») ;
    group_size = 0    : une seule échelle pour toute la matrice (« par tenseur ») ;
    group_size = g    : une échelle pour g poids consécutifs d'une même ligne.
    Renvoie (q, échelle) avec q entier dans [-(2^(b-1)-1), 2^(b-1)-1].
    """
    qmax = 2 ** (bits - 1) - 1
    w = w.detach().float()
    rows, cols = w.shape
    if group_size == 0:
        scale = (w.abs().max() / qmax).view(1, 1, 1)
        g = cols
    else:
        g = cols if group_size is None else group_size
        if cols % g:
            raise ValueError(f"{cols} colonnes non divisibles par des groupes de {g}")
        scale = w.view(rows, cols // g, g).abs().amax(-1, keepdim=True) / qmax
    scale = scale.clamp(min=1e-12)
    q = (w.view(rows, cols // g, g) / scale).round().clamp(-qmax, qmax)
    return q.view(rows, cols).to(torch.int8), scale


def pack4(q: torch.Tensor) -> torch.Tensor:
    """Range deux entiers de 4 bits par octet."""
    u = (q + 8).to(torch.uint8)
    return u[:, 0::2] | (u[:, 1::2] << 4)


def unpack4(p: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """Inverse de pack4, directement en flottant (opérations en place : moins d'allocations)."""
    return torch.stack((p & 0x0F, p >> 4), -1).view(p.shape[0], -1).to(dtype).sub_(8)


class _QuantMixin:
    def _store(self, weight, bits, group_size):
        self.bits, self.shape = bits, tuple(weight.shape)
        q, scale = quantize_tensor(weight, bits, group_size)
        self.packed = bits == 4 and self.shape[1] % 2 == 0
        self.register_buffer("qweight", pack4(q) if self.packed else q)
        self.register_buffer("scale", scale)

    def _dequant(self, qw, scale):
        q = unpack4(qw, scale.dtype) if self.packed else qw.to(scale.dtype)
        n, d = q.shape
        return q.view(n, scale.shape[1], -1).mul_(scale).view(n, d)

    def weight_bytes(self) -> int:
        """Taille stockée ; pour 2 et 3 bits, taille théorique (non compactée ici)."""
        q = self.shape[0] * self.shape[1] * self.bits / 8
        return int(q + self.scale.numel() * self.scale.element_size())


class QuantLinear(nn.Module, _QuantMixin):
    def __init__(self, layer: nn.Linear, bits: int, group_size: int | None):
        super().__init__()
        self._store(layer.weight, bits, group_size)
        self.bias = layer.bias

    @property
    def weight(self):
        return self._dequant(self.qweight, self.scale)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class QuantEmbedding(nn.Module, _QuantMixin):
    """Seules les lignes demandées sont reconstruites."""

    def __init__(self, layer: nn.Embedding, bits: int, group_size: int | None):
        super().__init__()
        self._store(layer.weight, bits, group_size)

    @property
    def weight(self):
        return self._dequant(self.qweight, self.scale)

    def forward(self, ids):
        flat = ids.reshape(-1)
        scale = self.scale if self.scale.shape[0] == 1 else self.scale[flat]
        return self._dequant(self.qweight[flat], scale).view(*ids.shape, -1)


class SplitAttention(nn.Module):
    """Remplace nn.MultiheadAttention (poids QKV fusionnés) par des couches linéaires
    ordinaires, afin que l'attention de CLIP soit quantifiable elle aussi."""

    def __init__(self, mha: nn.MultiheadAttention):
        super().__init__()
        self.h, self.batch_first = mha.num_heads, mha.batch_first
        d = mha.embed_dim
        self.qkv = nn.Linear(d, 3 * d)
        self.qkv.weight.data = mha.in_proj_weight.data.clone()
        self.qkv.bias.data = mha.in_proj_bias.data.clone()
        self.out = nn.Linear(d, d)
        self.out.weight.data = mha.out_proj.weight.data.clone()
        self.out.bias.data = mha.out_proj.bias.data.clone()

    def forward(self, q, k=None, v=None, need_weights=False, attn_mask=None, **_):
        x = q if self.batch_first else q.transpose(0, 1)
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = self.out(y.transpose(1, 2).reshape(b, n, d))
        return (y if self.batch_first else y.transpose(0, 1)), None


def split_attention(model: nn.Module) -> nn.Module:
    for name, child in list(model.named_children()):
        if isinstance(child, nn.MultiheadAttention):
            setattr(model, name, SplitAttention(child))
        else:
            split_attention(child)
    return model


def quantize_model(model: nn.Module, bits: int, group_size: int | None = None,
                   skip: tuple[str, ...] = ()) -> nn.Module:
    """Remplace sur place toutes les couches linéaires et d'embedding de texte."""
    for name, child in list(model.named_children()):
        if name in skip:
            continue
        if type(child) is nn.Linear:
            setattr(model, name, QuantLinear(child, bits, group_size))
        elif type(child) is nn.Embedding and child.num_embeddings > 5000:
            setattr(model, name, QuantEmbedding(child, bits, group_size))
        else:
            quantize_model(child, bits, group_size, skip)
    return model


def model_bytes(model: nn.Module) -> int:
    """Mémoire occupée par les poids (paramètres, entiers quantifiés et échelles)."""
    total, done = 0, set()
    for m in model.modules():
        if isinstance(m, _QuantMixin):
            total += m.weight_bytes()
            done |= {id(m.qweight), id(m.scale)}
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) not in done:
            done.add(id(t))
            total += t.numel() * t.element_size()
    return total


PRECISIONS = {
    "fp32": None,
    "int8": dict(bits=8, group_size=None),
    "int4": dict(bits=4, group_size=64),
}


def apply_precision(model: nn.Module, precision: str) -> nn.Module:
    cfg = PRECISIONS[precision]
    return model if cfg is None else quantize_model(model, **cfg)
