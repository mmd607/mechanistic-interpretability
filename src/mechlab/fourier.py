"""The Fourier analysis of a trained model, one model at a time (tensors without the leading S).

Claimed algorithm: embed a and b as waves cos(w a), sin(w a) for a few "key" frequencies w = 2 pi k / p; multiply them
in the MLP to get cos(w(a+b)), sin(w(a+b)); read out logit(c) = sum_k A_k cos(w_k (a + b - c)), which peaks at
c = a + b mod p. Every function below measures one link of that claim.
"""
from __future__ import annotations

import math

import torch

from .grok import nll
from .model import forward, grid


def basis(p, device="cpu"):
    """Orthonormal (p, p) real Fourier basis: row 0 constant, rows 2k-1 and 2k are cos and sin of frequency k."""
    n = torch.arange(p, dtype=torch.float64, device=device)
    F = [torch.full((p,), 1 / math.sqrt(p), dtype=torch.float64, device=device)]
    for k in range(1, (p - 1) // 2 + 1):
        F += [torch.cos(2 * math.pi * k * n / p) * math.sqrt(2 / p), torch.sin(2 * math.pi * k * n / p) * math.sqrt(2 / p)]
    return torch.stack(F)


def rows(ks):
    return [i for k in ks for i in (2 * k - 1, 2 * k)]


def one(P, s, device=None):
    return {k: v[s:s + 1].to(device or v.device) for k, v in P.items()}


@torch.no_grad()
def full(P1, p):
    a, b = grid(p, 1, P1["E"].device)
    lo, c = forward(P1, a, b, cache=True)
    return lo[0].double(), c["act"][0].double(), c["att"][0].double()


def embedding_power(P1, p):
    """Share of the number embedding's (non-constant) power at each frequency k = 1 .. (p-1)/2."""
    c = basis(p, P1["E"].device) @ P1["E"][0, :p].double()
    e = c.pow(2).sum(1)[1:].view(-1, 2).sum(1)
    return e / e.sum()


def cosine_component(lo, p):
    """Least-squares coefficients A_k of cos(w_k (a+b-c)) in the logits, and the share of logit variance (after removing
    each input's mean over c, which softmax ignores) that sum_k A_k cos(...) explains."""
    a, b = grid(p, 1, lo.device)
    lo = lo - lo.mean(-1, keepdim=True)
    # average the logits over all (a, b, c) with the same residue a + b - c; cosines depend on nothing else
    r = (a[0] + b[0])[:, None] - torch.arange(p, device=lo.device)[None]
    prof = torch.zeros(p, dtype=torch.float64, device=lo.device).index_add_(0, (r % p).flatten(), lo.flatten()) / p**2
    n = torch.arange(p, device=lo.device, dtype=torch.float64)
    A = torch.stack([(prof * torch.cos(2 * math.pi * k * n / p)).sum() * 2 / p for k in range(1, (p - 1) // 2 + 1)])
    return A, float((A.pow(2) / 2).sum() / lo.pow(2).mean())


def key_frequencies(lo, p, thr=0.02):
    """Frequencies carrying more than `thr` of the cosine component's variance, largest first."""
    A, _ = cosine_component(lo, p)
    sh = A.clamp(min=0).pow(2)
    sh = sh / sh.sum()
    return [int(k) + 1 for k in sh.argsort(descending=True) if sh[k] > thr]


def sum_projection(lo, p, ks):
    """The part of the logits that varies with (a, b) as cos(w(a+b)) or sin(w(a+b)) for w in ks (any function of c)."""
    a, b = grid(p, 1, lo.device)
    n = ((a[0] + b[0]) % p)
    B = basis(p, lo.device)[rows(ks)][:, n] / math.sqrt(p)           # orthonormal functions of (a, b)
    return B.T @ (B @ lo)


def progress(P1, p, M, ks):
    """Nanda et al.'s progress measures: loss with only the key components (restricted, all pairs) and with exactly
    those components removed (excluded, training pairs). Full train and test loss for comparison."""
    lo, _, _ = full(P1, p)
    a, b = grid(p, 1, lo.device)
    y = (a[0] + b[0]) % p
    part = sum_projection(lo, p, ks)
    f = lambda z: nll(z, y)  # noqa: E731
    return dict(train=float(f(lo)[M].mean()), test=float(f(lo)[~M].mean()),
                restricted=float(f(part + lo.mean(0)).mean()), excluded=float(f(lo - part)[M].mean()))


@torch.no_grad()
def ablate_embedding(P1, p, ks, keep):
    """Accuracy on all pairs after projecting the number embeddings onto the key frequencies (keep=True, plus the
    constant) or off them (keep=False): a causal test, not a correlation."""
    F = basis(p, P1["E"].device)[rows(ks)]
    E = P1["E"][0, :p].double()
    part = F.T @ (F @ E)
    new = part + E.mean(0) if keep else E - part
    Q = dict(P1)
    Q["E"] = torch.cat([new.float(), P1["E"][0, p:]])[None]
    lo, _, _ = full(Q, p)
    a, b = grid(p, 1, lo.device)
    return float((lo.argmax(-1) == (a[0] + b[0]) % p).double().mean())


def neuron_frequencies(act, p):
    """For every MLP neuron, the single frequency whose eight terms (cos/sin of wa, of wb, and their products) explain
    most of its variance over all inputs, and that share."""
    F = basis(p, act.device)
    A = act.view(p, p, -1)
    c = torch.einsum("ia,jb,abn->ijn", F, F, A).pow(2)
    tot = c.sum((0, 1)) - c[0, 0]
    sh = []
    for k in range(1, (p - 1) // 2 + 1):
        i = [2 * k - 1, 2 * k]
        sh.append((c[i][:, 0].sum(0) + c[0][i].sum(0) + c[i][:, i].sum((0, 1))) / tot.clamp(min=1e-12))
    best, k = torch.stack(sh).max(0)
    return k + 1, best, tot > 1e-6 * tot.max()
