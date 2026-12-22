"""One-layer transformer on "a b =" -> (a + b) mod p, batched over models: every weight has a leading dimension S.

No layer norm and no biases outside the MLP, as in Nanda et al. (2023). Only the last position ("=") is read out, and
with a single layer only that position's query matters, so attention is computed from "=" to the three tokens.
"""
from __future__ import annotations

import math

import torch

KEYS = ["E", "pos", "Q", "K", "V", "O", "Win", "bin", "Wout", "bout", "U"]


def init(S, p, d=128, H=4, m=512, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    dh = d // H

    def r(*shape, scale):
        return (torch.randn(S, *shape, generator=g) * scale).to(device).requires_grad_()

    a = 1 / math.sqrt(d)
    P = dict(E=r(p + 1, d, scale=a), pos=r(3, d, scale=a), Q=r(H, d, dh, scale=a), K=r(H, d, dh, scale=a),
             V=r(H, d, dh, scale=a), O=r(H, dh, d, scale=a), Win=r(d, m, scale=a), Wout=r(m, d, scale=1 / math.sqrt(m)),
             U=r(d, p, scale=a))
    P["bin"] = torch.zeros(S, m, device=device, requires_grad=True)
    P["bout"] = torch.zeros(S, d, device=device, requires_grad=True)
    return P


def forward(P, a, b, cache=False):
    """a, b: (S, N) integer tokens. Returns logits (S, N, p), optionally with the attention and MLP activations."""
    S = a.shape[0]
    s = torch.arange(S, device=a.device)[:, None]
    p = P["E"].shape[1] - 1
    x = torch.stack([P["E"][s, a] + P["pos"][:, None, 0], P["E"][s, b] + P["pos"][:, None, 1],
                     (P["E"][:, p] + P["pos"][:, 2])[:, None].expand(-1, a.shape[1], -1)], 2)      # S N 3 d
    q = torch.einsum("shde,sd->she", P["Q"], P["E"][:, p] + P["pos"][:, 2])                         # S H dh
    k = torch.einsum("sntd,shde->snhte", x, P["K"])
    v = torch.einsum("sntd,shde->snhte", x, P["V"])
    att = (torch.einsum("she,snhte->snht", q, k) / math.sqrt(q.shape[-1])).softmax(-1)
    z = torch.einsum("snht,snhte->snhe", att, v)
    res = x[:, :, 2] + torch.einsum("snhe,shed->snd", z, P["O"])
    act = torch.relu(torch.baddbmm(P["bin"][:, None], res, P["Win"]))
    out = res + torch.baddbmm(P["bout"][:, None], act, P["Wout"])
    logits = torch.bmm(out, P["U"])
    return (logits, dict(att=att, act=act, res=out)) if cache else logits


def grid(p, S, device="cpu"):
    """All p^2 inputs in row-major order: row a, column b."""
    n = torch.arange(p * p, device=device)
    return (n // p).expand(S, -1), (n % p).expand(S, -1)
