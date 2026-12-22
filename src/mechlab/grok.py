"""Full-batch training of many models at once, each with its own seed, weight decay and training fraction."""
from __future__ import annotations

import time

import torch

from .model import forward, grid, init


def split(p, fracs, seed=0, device="cpu"):
    """Boolean (S, p*p) mask of training pairs: an independent random subset per model."""
    g = torch.Generator().manual_seed(seed + 1)
    M = torch.zeros(len(fracs), p * p, dtype=torch.bool)
    for s, f in enumerate(fracs):
        M[s, torch.randperm(p * p, generator=g)[: int(f * p * p)]] = True
    return M.to(device)


def nll(logits, y):
    """Per-example cross-entropy in float64: near-zero losses underflow in float32 and destabilise training."""
    return -logits.double().log_softmax(-1).gather(-1, y[..., None])[..., 0]


@torch.no_grad()
def evaluate(P, p, M, chunk=4096):
    S = M.shape[0]
    a, b = grid(p, S, M.device)
    y = (a + b) % p
    L, C = [], []
    for i in range(0, p * p, chunk):
        lo = forward(P, a[:, i:i + chunk], b[:, i:i + chunk])
        L.append(nll(lo, y[:, i:i + chunk]))
        C.append((lo.argmax(-1) == y[:, i:i + chunk]).double())
    L, C = torch.cat(L, 1), torch.cat(C, 1)
    tr, te = M.double(), (~M).double()
    f = lambda v, w: ((v * w).sum(1) / w.sum(1)).tolist()  # noqa: E731
    return dict(train_loss=f(L, tr), test_loss=f(L, te), train_acc=f(C, tr), test_acc=f(C, te))


def train(p, wd, fracs, steps, seed=0, device="cpu", lr=1e-3, every=100, snap=0, log=print, **kw):
    """AdamW written out so that weight decay can differ between models. Returns params, mask, curve, snapshots."""
    S = len(wd)
    P = init(S, p, seed=seed, device=device, **kw)
    M = split(p, fracs, seed, device)
    n = int(M.sum(1).max())
    idx = torch.zeros(S, n, dtype=torch.long, device=device)
    w = torch.zeros(S, n, device=device, dtype=torch.float64)
    for s in range(S):
        j = M[s].nonzero()[:, 0]
        idx[s, : len(j)] = j
        w[s, : len(j)] = 1 / len(j)
    a, b = idx // p, idx % p
    y = (a + b) % p
    decay = 1 - lr * torch.tensor(wd, device=device, dtype=torch.float32)
    par = list(P.values())
    opt = torch.optim.Adam(par, lr=lr, betas=(0.9, 0.98), fused=device != "cpu")
    curve, snaps, t0 = [], [], time.time()
    for t in range(steps + 1):
        if t % every == 0:
            curve.append(dict(step=t, **evaluate(P, p, M)))
            if t % (every * 50) == 0:
                log(f"  step {t:6d}  train {sum(curve[-1]['train_acc']) / S:.3f}  test "
                    f"{sum(curve[-1]['test_acc']) / S:.3f}  ({time.time() - t0:.0f}s)")
        if snap and t % snap == 0:
            snaps.append((t, {k: v.detach().cpu().clone() for k, v in P.items()}))
        if t == steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (t + 1) / 10)
        loss = (nll(forward(P, a, b), y) * w).sum()              # models are independent, so gradients do not mix
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            for q in par:
                q.mul_(decay.view(-1, *[1] * (q.dim() - 1)))
        opt.step()
    return {k: v.detach() for k, v in P.items()}, M, curve, snaps


def grok_step(curve, s, thr=0.95, key="test_acc"):
    """First evaluated step at which model s reaches the threshold, or None."""
    return next((c["step"] for c in curve if c[key][s] >= thr), None)
