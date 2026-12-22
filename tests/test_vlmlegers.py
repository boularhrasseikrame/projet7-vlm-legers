"""Tests rapides : aucun poids ni jeu de données à télécharger."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlmlegers import beit3, metrics, quantize  # noqa: E402
from vlmlegers.data import tokenize  # noqa: E402


def test_pack4_sans_perte():
    q = torch.randint(-7, 8, (5, 64), dtype=torch.int8)
    assert torch.equal(quantize.unpack4(quantize.pack4(q)), q.float())
    assert quantize.pack4(q).numel() == q.numel() // 2


@pytest.mark.parametrize("bits,group", [(8, None), (4, 64), (4, 0), (3, None)])
def test_erreur_bornee_par_un_demi_pas(bits, group):
    w = torch.randn(16, 128)
    layer = nn.Linear(128, 16)
    layer.weight.data = w
    q = quantize.QuantLinear(layer, bits, group)
    err = (q.weight - w).abs().view(16, q.scale.shape[1], -1)
    assert (err <= q.scale / 2 + 1e-6).all()


def test_plus_de_bits_moins_d_erreur_et_moins_de_memoire():
    layer = nn.Linear(256, 256)
    e8, e4 = (float((quantize.QuantLinear(layer, b, 64).weight - layer.weight).abs().mean()) for b in (8, 4))
    assert e8 < e4
    m8, m4 = (quantize.QuantLinear(layer, b, 64).weight_bytes() for b in (8, 4))
    assert m4 < m8 < layer.weight.numel() * 4


def test_attention_separee_identique():
    a = nn.MultiheadAttention(32, 4, batch_first=True).eval()
    x = torch.randn(2, 5, 32)
    mask = torch.triu(torch.full((5, 5), float("-inf")), 1)
    ref = a(x, x, x, need_weights=False, attn_mask=mask)[0]
    assert torch.allclose(ref, quantize.SplitAttention(a)(x, x, x, attn_mask=mask)[0], atol=1e-5)


@pytest.fixture(scope="module")
def petit():
    """BEiT-3 miniature à poids aléatoires, avec un tokeniseur factice."""
    old = beit3.LAYERS, beit3.VOCAB
    beit3.LAYERS, beit3.VOCAB = 2, 50
    torch.manual_seed(0)
    cap = beit3.Beit3Captioner.__new__(beit3.Beit3Captioner)
    cap.device, cap.transform = "cpu", beit3._transform(32)
    cap.model = beit3._Captioner(32).eval()

    class Tok:
        mask = 49
        encode = staticmethod(lambda t: [0] + [int(w) for w in t.split()] + [2])
        decode = staticmethod(lambda ids: " ".join(str(int(i)) for i in ids if i > 3))
    cap.tok = Tok()
    yield cap
    beit3.LAYERS, beit3.VOCAB = old


def test_score_en_un_passage_egal_au_mot_a_mot(petit):
    """Le calcul groupé doit donner la même probabilité que mot par mot, sans fuite du futur."""
    from PIL import Image
    im = Image.new("RGB", (40, 40), "red")
    cache = petit.encode(im)
    ids = [0, 7, 12, 9, 2]
    total = 0.0
    with torch.inference_mode():
        for t in range(1, len(ids)):
            x = torch.tensor([ids[:t] + [petit.tok.mask]])
            n = x.shape[1]
            mask = torch.cat([torch.ones(n, cache[0][0].shape[2]), torch.tril(torch.ones(n, n))], 1).bool()
            out, _ = petit.model.beit3.text(x, torch.arange(n), mask, cache)
            total += petit.model.mlm_head(out[0, -1]).log_softmax(-1)[ids[t]].item()
    a, _ = petit.score_texts(["7 12 9", "5 6 7 8 9 10"], cache=cache).tolist()
    assert a == pytest.approx(total / 4, abs=1e-4)


def test_faisceaux_score_coherent(petit):
    """Le score rendu par la recherche par faisceaux est bien celui de la phrase rendue."""
    from PIL import Image
    cache = petit.encode(Image.new("RGB", (40, 40), "blue"))
    petit.model.mlm_head.bias.data[2] = petit.model.mlm_head.bias.data[2] + 2   # favorise la fin
    text, score = petit.caption(cache=cache, beams=3, max_len=8, length_penalty=0.0)
    seq = petit.tok.encode(text)
    if all(i > 3 for i in seq[1:-1]):
        assert score == pytest.approx(float(petit.score_texts([text], cache=cache)[0]) * (len(seq) - 1), abs=1e-3)


def test_metriques():
    assert tokenize("A dog, runs .") == ["a", "dog", "runs"]
    x = np.arange(20.0)
    assert metrics.correlations(x, x)["spearman"] == pytest.approx(1)
    lo, hi = metrics.bootstrap(lambda i: metrics.correlations(x[i], x[i] % 7)["spearman"], np.arange(20), 50)
    assert lo <= hi
    m = metrics.caption_metrics(["a dog runs"], [["a dog runs", "the dog"]])
    assert m["BLEU-1"][0] == pytest.approx(1, abs=1e-6)
