"""The benchmark behind the README.

    grok    5 seeds of the modular-addition transformer (p = 113): curves, progress measures, causal ablations, neurons
    sweep   when does it grok? weight decay and training fraction, 3 seeds each, all trained in one batch
    sae     sparse autoencoders (L1 and TopK) on data with known features, from very sparse to dense
"""
from __future__ import annotations

import time

import torch

from . import fourier, grok, sae

STAGES = ["grok", "sweep", "sae"]
P = 113


def stage_grok(dev, quick, log):
    S = 2 if quick else 5
    p = 23 if quick else P
    steps = 1000 if quick else 20_000
    W, M, curve, snaps = grok.train(p, [1.0] * S, [0.3] * S, steps, seed=0, device=dev, snap=steps // 50, log=log)
    out = dict(p=p, steps=steps, curve=curve, seeds=[])
    for s in range(S):
        P1 = fourier.one(W, s)
        lo, act, _ = fourier.full(P1, p)
        A, fve = fourier.cosine_component(lo, p)
        ks = fourier.key_frequencies(lo, p)
        power = fourier.embedding_power(P1, p)
        k, share, alive = fourier.neuron_frequencies(act, p)
        good = alive & (share > 0.85)
        other = [j for j in range(1, (p - 1) // 2 + 1) if j not in ks]
        r = torch.randperm(len(other), generator=torch.Generator().manual_seed(s))[: len(ks)].tolist()
        d = dict(keys=ks, A=A.tolist(), fve=fve, power=power.tolist(), key_power=float(power[[j - 1 for j in ks]].sum()),
                 keep_key=fourier.ablate_embedding(P1, p, ks, True), drop_key=fourier.ablate_embedding(P1, p, ks, False),
                 drop_random=fourier.ablate_embedding(P1, p, [other[i] for i in r], False),
                 drop_one=[fourier.ablate_embedding(P1, p, [j], False) for j in ks],
                 neuron_share=share[alive].tolist(), tuned=float(good.double().sum() / alive.double().sum()),
                 tuned_to_key=float(sum((k[good] == j).sum() for j in ks) / max(int(good.sum()), 1)),
                 grok_step=grok.grok_step(curve, s), memorise_step=grok.grok_step(curve, s, 0.99, "train_acc"),
                 progress=[dict(step=t, **fourier.progress(fourier.one(q, s, dev), p, M[s], ks)) for t, q in snaps])
        out["seeds"].append(d)
        log(f"  seed {s}: keys {ks}  FVE {fve:.3f}  keep {d['keep_key']:.3f}  drop {d['drop_key']:.3f}  drop random "
            f"{d['drop_random']:.3f}  tuned {d['tuned']:.2f} (to key {d['tuned_to_key']:.2f})  grok at {d['grok_step']}")
    return out


def stage_sweep(dev, quick, log):
    p = 23 if quick else P
    S = 1 if quick else 3
    conf = [(w, 0.3) for w in (0.0, 0.1, 0.3, 1.0, 3.0)] + [(1.0, f) for f in (0.15, 0.2, 0.25, 0.4, 0.5)]
    cs = [c for c in conf for _ in range(S)]
    _, _, curve, _ = grok.train(p, [c[0] for c in cs], [c[1] for c in cs], 500 if quick else 20_000, seed=100, device=dev,
                                every=100 if quick else 250, log=log)
    rows = [dict(wd=w, frac=f, step=grok.grok_step(curve, i), memorise=grok.grok_step(curve, i, 0.99, "train_acc"),
                 train=curve[-1]["train_acc"][i], test=curve[-1]["test_acc"][i]) for i, (w, f) in enumerate(cs)]
    for r in rows:
        log("  " + str(r))
    return dict(rows=rows, steps=curve[-1]["step"])


def stage_sae(dev, quick, log):
    G, n = (64, 16) if quick else (256, 64)
    steps = 200 if quick else 10_000
    out = dict(G=G, n=n, chance=sae.random_level(G, n), welch=sae.welch_bound(G, n), runs=[], width=[])
    for l0 in ([2] if quick else [1, 2, 4, 8, 16, 32]):
        l1 = [0.03, 0.1, 0.2, 0.3, 0.5, 0.8, 1.1, 1.5]
        ks = sorted({max(1, round(l0 * f)) for f in (0.5, 1, 1.5, 2, 4)})
        for seed in range(1 if quick else 3):
            d = sae.Features(G, n, l0, seed=seed, device=dev)
            W = sae.train_sae(d, l1 + [0.0] * len(ks), [0] * len(l1) + ks, m=G, steps=steps, seed=seed)
            for conf, r in zip([("l1", v) for v in l1] + [("topk", v) for v in ks], sae.score(W, d)):
                out["runs"].append(dict(true_l0=l0, seed=seed, kind=conf[0], knob=conf[1], **r))
        for kind in ("l1", "topk"):
            b = max((r for r in out["runs"] if r["true_l0"] == l0 and r["kind"] == kind), key=lambda r: r["recovered"])
            log(f"  L0 {l0:2d} {kind:4s} best: " + "  ".join(f"{a} {b[a]:.3f}" for a in ("knob", "recovered", "mmcs", "fvu", "l0", "scale")))
    for m in ([32] if quick else [64, 128, 256, 512, 1024]):
        for seed in range(1 if quick else 3):
            d = sae.Features(G, n, 4, seed=seed, device=dev)
            out["width"].append(dict(m=m, seed=seed, **sae.score(sae.train_sae(d, [0.0], [4], m=m, steps=steps, seed=seed), d)[0]))
        log(f"  width {m}: " + str({a: round(v, 3) for a, v in out["width"][-1].items()}))
    return out


def run(only=None, quick=False, log=print):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        torch.set_num_threads(4)
    res = dict(seconds={}, config=dict(device=dev, quick=quick))
    for s in only or STAGES:
        t = time.time()
        log(f"== {s}")
        res[s] = globals()[f"stage_{s}"](dev, quick, log)
        res["seconds"][s] = time.time() - t
        log(f"   {res['seconds'][s]:.0f}s")
    return res
