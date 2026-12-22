import math

import torch

from mechlab import fourier, grok, sae
from mechlab.model import forward, grid, init

torch.set_num_threads(2)


def test_fourier_basis_is_orthonormal():
    F = fourier.basis(23)
    assert torch.allclose(F @ F.T, torch.eye(23, dtype=torch.float64), atol=1e-10)


def test_batched_models_are_independent():
    P = init(3, 11, d=16, H=2, m=32, seed=0)
    a, b = grid(11, 3)
    full = forward(P, a, b)
    solo = forward(fourier.one(P, 1), a[:1], b[:1])
    assert torch.allclose(full[1], solo[0], atol=1e-5)


def ideal_logits(p, ks):
    a, b = grid(p, 1)
    d = (a[0] + b[0])[:, None] - torch.arange(p)[None]
    return sum(A * torch.cos(2 * math.pi * k * d.double() / p) for k, A in ks.items())


def test_cosine_component_recovers_a_planted_algorithm():
    p, ks = 23, {3: 5.0, 7: 2.0}
    lo = ideal_logits(p, ks) + torch.randn(p * p, 1, dtype=torch.float64)      # per-input offsets must not matter
    A, fve = fourier.cosine_component(lo, p)
    assert abs(A[2].item() - 5) < 1e-8 and abs(A[6].item() - 2) < 1e-8 and abs(fve - 1) < 1e-8
    assert fourier.key_frequencies(lo, p) == [3, 7]


def test_sum_projection_keeps_only_the_named_frequencies():
    p = 23
    lo = ideal_logits(p, {3: 5.0, 7: 2.0})
    assert torch.allclose(fourier.sum_projection(lo, p, [3]), ideal_logits(p, {3: 5.0}), atol=1e-9)
    assert torch.allclose(fourier.sum_projection(lo, p, [3, 7]), lo, atol=1e-9)


def test_neuron_frequency_of_a_planted_neuron():
    p = 23
    a, b = grid(p, 1)
    w = 2 * math.pi * 5 / p
    act = (torch.cos(w * a[0]) * torch.cos(w * b[0]) + 0.3 * torch.sin(w * a[0]) + 1)[:, None].double()
    k, share, _ = fourier.neuron_frequencies(act, p)
    assert k.item() == 5 and share.item() > 0.999


def test_training_memorises_and_split_is_respected():
    P, M, curve, _ = grok.train(11, [0.1, 0.1], [0.5, 0.8], 300, d=32, H=2, m=64, every=100, log=lambda s: None)
    assert M.sum(1).tolist() == [int(0.5 * 121), int(0.8 * 121)]
    assert min(curve[-1]["train_acc"]) > 0.95


def test_feature_data_has_requested_sparsity():
    d = sae.Features(G=128, n=32, l0=5.0)
    x, a = d.sample(20_000)
    assert abs((a > 0).double().sum(1).mean().item() - 5) < 0.2
    assert torch.allclose(x, a @ d.F)


def test_topk_code_has_at_most_k_active():
    d = sae.Features(G=32, n=16, l0=2.0)
    W = sae.train_sae(d, [0.0, 0.05], [3, 0], m=32, steps=5, batch=64)
    z = sae.encode(W, d.sample(200)[0])
    assert (z[0] > 0).sum(-1).max() <= 3 and (z[1] > 0).sum(-1).max() > 3


def test_sae_recovers_sparse_features():
    d = sae.Features(G=32, n=16, l0=1.5, zipf=0.0)
    s = sae.score(sae.train_sae(d, [0.0], [2], m=32, steps=2500, batch=512, lr=3e-3), d, 4000)[0]
    assert s["mmcs"] > 0.85 > sae.random_level(32, 16) + 0.1


def test_perfect_dictionary_scores_perfectly():
    d = sae.Features(G=8, n=8, l0=2.0, zipf=0.0)
    d.F = torch.eye(8)
    W = dict(dec=torch.eye(8)[None], enc=torch.eye(8)[None], b=torch.zeros(1, 8), be=torch.zeros(1, 8), k=torch.tensor([0]))
    s = sae.score(W, d, 2000)[0]
    assert s["recovered"] == 1 and s["f1"] == 1 and s["fvu"] < 1e-9 and abs(s["scale"] - 1) < 1e-6
