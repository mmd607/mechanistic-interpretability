"""`python -m mechlab benchmark [--quick] [--only STAGE ...]` writes docs/results.json and docs/benchmark.png."""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import STAGES, run  # noqa: E402

BLUE, GREEN, RED, ORANGE, GREY = "#2563eb", "#16a34a", "#dc2626", "#ea580c", "#6b7280"


def plot(res, path):
    fig, axs = plt.subplots(2, 3, figsize=(17.5, 10))
    if "grok" in res:
        g = res["grok"]
        x = [c["step"] for c in g["curve"]]
        ax = axs[0, 0]
        for key, col, lab in (("train_acc", GREY, "training pairs"), ("test_acc", BLUE, "held-out pairs")):
            y = np.array([c[key] for c in g["curve"]])
            ax.plot(x, y.mean(1), color=col, label=lab)
            ax.fill_between(x, y.min(1), y.max(1), color=col, alpha=0.2, lw=0)
        ax.set(xlabel="training step", ylabel="accuracy", title="(a) Grokking: memorise first, generalise much later")
        ax.legend(fontsize=9, loc="center right")
        ax = axs[0, 1]
        pr = [s["progress"] for s in g["seeds"]]
        for key, col, lab in (("train", GREY, "training loss"), ("test", BLUE, "held-out loss"),
                              ("restricted", GREEN, "only key frequencies"), ("excluded", RED, "key frequencies removed (train pairs)")):
            y = np.array([[q[key] for q in s] for s in pr])
            ax.plot([q["step"] for q in pr[0]], np.exp(np.log(y).mean(0)), color=col, label=lab)
        ax.set(yscale="log", xlabel="training step", ylabel="cross-entropy (geometric mean)",
               title="(b) The circuit forms gradually, before test accuracy jumps")
        ax.legend(fontsize=8)
        ax = axs[0, 2]
        s0 = g["seeds"][0]
        k = np.arange(1, len(s0["power"]) + 1)
        ax.bar(k, s0["power"], color=[RED if i in s0["keys"] else "#cbd5e1" for i in k])
        ax.set(xlabel="frequency k", ylabel="share of embedding power",
               title=f"(c) Seed 0 embeds numbers as {len(s0['keys'])} waves: k = {', '.join(map(str, sorted(s0['keys'])))}")
        ax = axs[1, 0]
        labs = [("keep_key", "keep only\nkey freqs", GREEN), ("drop_random", "remove as many\nother freqs", GREY),
                ("drop_key", "remove\nkey freqs", RED)]
        for i, (key, _, col) in enumerate(labs):
            v = [s[key] for s in g["seeds"]]
            ax.bar(i, np.mean(v), color=col, alpha=0.75)
            ax.plot([i] * len(v), v, "k.", ms=5)
        ax.axhline(1 / g["p"], color="k", ls=":", lw=1, label="chance")
        ax.set_xticks(range(3), [q[1] for q in labs])
        ax.set(ylabel="accuracy on all pairs", title="(d) Causal test: edit the number embeddings")
        ax.legend(fontsize=9, loc="upper right")
    if "sweep" in res:
        ax = axs[1, 1]
        rows, end = res["sweep"]["rows"], res["sweep"]["steps"]
        wds = sorted({r["wd"] for r in rows if r["frac"] == 0.3})
        fr = sorted({r["frac"] for r in rows if r["wd"] == 1.0})
        pos, ticks = 0, []
        for grp, vals, key, col in (("wd", wds, "wd", ORANGE), ("frac", fr, "frac", BLUE)):
            for v in vals:
                sel = [r for r in rows if r[key] == v and (r["frac"] == 0.3 if grp == "wd" else r["wd"] == 1.0)]
                for j, r in enumerate(sel):
                    ok = r["step"] is not None
                    ax.plot(pos + 0.15 * (j - 1), r["step"] if ok else end * 1.12, "o" if ok else "x", color=col, ms=7)
                ticks.append((pos, f"{v:g}"))
                pos += 1
            pos += 0.7
        ax.axhline(end, color="k", ls=":", lw=1)
        ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks])
        ax.set(ylabel="step reaching 95% held-out accuracy", ylim=(0, end * 1.2),
               xlabel="weight decay (30% of pairs)          training fraction (decay 1)",
               title="(e) When does it grok? (x = not within the run)")
    if "sae" in res:
        ax = axs[1, 2]
        runs = res["sae"]["runs"]
        l0s = sorted({r["true_l0"] for r in runs})
        for kind, col, lab in (("l1", ORANGE, "L1"), ("topk", BLUE, "TopK")):
            best = []
            for l in l0s:
                cfg = {}
                for r in runs:
                    if r["true_l0"] == l and r["kind"] == kind:
                        cfg.setdefault(r["knob"], []).append(r)
                best.append(max(cfg.values(), key=lambda c: np.mean([q["recovered"] for q in c])))
            y = np.array([[q["recovered"] for q in b] for b in best])
            ax.plot(l0s, y.mean(1), "o-", color=col, label=f"{lab}: true features recovered")
            ax.fill_between(l0s, y.min(1), y.max(1), color=col, alpha=0.15, lw=0)
            ax.plot(l0s, [1 - np.mean([q["fvu"] for q in b]) for b in best], "--", color=col, lw=1.2,
                    label=f"{lab}: variance explained")
        ax.set_xscale("log", base=2)
        ax.set_xticks(l0s, [str(v) for v in l0s])
        ax.set(xlabel="true number of active features per input", ylabel="share", ylim=(-0.03, 1.03),
               title=f"(f) SAEs on {res['sae']['G']} known features in {res['sae']['n']} dimensions")
        ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("Mechanistic interpretability: a grokked transformer taken apart, and sparse autoencoders with ground truth",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mechlab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--only", nargs="*", choices=list(STAGES))
    b.add_argument("--out", default="docs")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "results.json")
    old = json.load(open(jp)) if (a.only and os.path.exists(jp)) else {}
    res = run(a.only, a.quick)
    secs = {**old.get("seconds", {}), **res.pop("seconds")}
    old.update(res)
    old["seconds"] = secs
    with open(jp, "w") as f:
        json.dump(old, f)
    plot(old, os.path.join(a.out, "benchmark.png"))
    print("wrote", jp)
    return 0
