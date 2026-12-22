"""Sparse autoencoders on data whose true features are known, batched over configurations.

Data: x = sum_i a_i f_i with G unit directions f_i in R^n, G > n (superposition). Feature i is active with its own
probability (Zipf-like), independently, with amplitude U(0.5, 1.5). Because the f_i are known, "did the SAE find the
real features?" has an answer, separate from "does it reconstruct well?".
"""
from __future__ import annotations

import math

import torch


class Features:
    def __init__(self, G=256, n=64, l0=4.0, zipf=0.5, seed=0, device="cpu"):
        g = torch.Generator().manual_seed(seed)
        f = torch.randn(G, n, generator=g)
        self.F = (f / f.norm(dim=1, keepdim=True)).to(device)
        w = torch.arange(1, G + 1).double().pow(-zipf)
        lo, hi = 0.0, 1e6
        for _ in range(100):                                    # scale so that the expected number active is l0
            c = (lo + hi) / 2
            lo, hi = (c, hi) if (c * w).clamp(max=0.9).sum() < l0 else (lo, c)
        self.prob = (c * w).clamp(max=0.9).float().to(device)
        self.gen = torch.Generator(device=device).manual_seed(seed + 1)

    def sample(self, N):
        dev = self.F.device
        on = torch.rand(N, len(self.F), generator=self.gen, device=dev) < self.prob
        a = on * (0.5 + torch.rand(N, len(self.F), generator=self.gen, device=dev))
        return a @ self.F, a


def encode(W, x):
    """x (B, n) -> codes (C, B, m). L1 rows use ReLU; TopK rows keep the k largest pre-activations."""
    pre = torch.einsum("bn,cnm->cbm", x, W["enc"]) - torch.einsum("cn,cnm->cm", W["b"], W["enc"])[:, None] + W["be"][:, None]
    z = torch.relu(pre)
    km = int(W["k"].max())
    if km:
        top, i = z.topk(km, -1)
        top = top * (torch.arange(km, device=x.device) < W["k"][:, None, None])
        z = torch.where(W["k"][:, None, None] > 0, torch.zeros_like(z).scatter(-1, i, top), z)
    return z


def decode(W, z):
    return torch.einsum("cbm,cmn->cbn", z, W["dec"]) + W["b"][:, None]


def train_sae(data, l1, k, m=256, steps=10_000, batch=2048, lr=1e-3, seed=0):
    """One SAE per entry of l1 / k (use 0 for the unused one). Decoder rows stay on the unit sphere."""
    dev = data.F.device
    n = data.F.shape[1]
    C = len(l1)
    g = torch.Generator().manual_seed(seed)
    dec = torch.randn(C, m, n, generator=g)
    dec = (dec / dec.norm(dim=-1, keepdim=True)).to(dev)
    W = dict(dec=dec.clone().requires_grad_(), enc=dec.transpose(1, 2).clone().requires_grad_(),
             b=torch.zeros(C, n, device=dev, requires_grad=True), be=torch.zeros(C, m, device=dev, requires_grad=True))
    lam = torch.tensor(l1, device=dev, dtype=torch.float32)
    fixed = dict(k=torch.tensor(k, device=dev))
    opt = torch.optim.Adam(W.values(), lr=lr, betas=(0.9, 0.99))
    for t in range(steps):
        for gr in opt.param_groups:
            gr["lr"] = lr * min(1.0, (t + 1) / 200, 5 * (steps - t) / steps)
        x, _ = data.sample(batch)
        z = encode({**W, **fixed}, x)
        err = (decode(W, z) - x).pow(2).sum(-1).mean(1)
        loss = (err + lam * min(1.0, t / (0.1 * steps)) * z.sum(-1).mean(1)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            W["dec"].div_(W["dec"].norm(dim=-1, keepdim=True))
    return {**{a: b.detach() for a, b in W.items()}, **fixed}


@torch.no_grad()
def score(W, data, N=20_000):
    """Reconstruction next to ground-truth recovery, per configuration."""
    x, a = data.sample(N)
    z = encode(W, x)
    fvu = (decode(W, z) - x).pow(2).sum((1, 2)) / (x - x.mean(0)).pow(2).sum()
    cos = torch.einsum("cmn,gn->cgm", W["dec"], data.F)
    alive = (z > 0).any(1)
    best, j = cos.masked_fill(~alive[:, None], -1).max(-1)       # best live latent for every true feature
    out = []
    for c in range(len(z)):
        zz = z[c][:, j[c]]
        on = a > 0
        tp = ((zz > 0) & on).sum(0).double()
        f1 = 2 * tp / ((zz > 0).sum(0) + on.sum(0)).clamp(min=1)
        shrink = (zz * a).sum() / (a * a).sum()
        out.append(dict(fvu=float(fvu[c]), l0=float((z[c] > 0).double().sum(1).mean()), dead=float((~alive[c]).double().mean()),
                        mmcs=float(best[c].mean()), recovered=float((best[c] > 0.9).double().mean()), f1=float(f1.mean()),
                        scale=float(shrink)))
    return out


def random_level(G, n, seed=0):
    """Mean max cosine similarity that a random dictionary of the same size reaches: the chance level."""
    g = torch.Generator().manual_seed(seed + 99)
    a, b = torch.randn(G, n, generator=g), torch.randn(G, n, generator=g)
    return float(((a / a.norm(dim=1, keepdim=True)) @ (b / b.norm(dim=1, keepdim=True)).T).max(1).values.mean())


def welch_bound(G, n):
    """No G unit vectors in R^n can have a largest |cosine| below this: interference is unavoidable when G > n."""
    return math.sqrt((G - n) / (n * (G - 1)))
