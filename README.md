<p align="center"><img src="docs/banner.svg" width="100%" alt="Mechanistic interpretability"></p>

# Mechanistic interpretability: reverse-engineering networks where the answer can be checked

[![tests](https://github.com/mmd607/mechanistic-interpretability/actions/workflows/tests.yml/badge.svg)](https://github.com/mmd607/mechanistic-interpretability/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Licence](https://img.shields.io/badge/licence-MIT-2f7a54)

[What is implemented](#what-is-implemented) · [Results](#results-docsresultsjson) · [Honest caveats](#honest-caveats) · [Run it](#run-it)

Two studies, from scratch in PyTorch:

1. **Grokking.** A one-layer transformer learns addition modulo 113. It memorises, then much later suddenly generalises.
   Which algorithm did it learn? The proposed answer is tested by *editing the network*, not only by looking at it.
2. **Sparse autoencoders (SAEs).** These are the standard tool for finding features inside language models, where nobody
   knows the true features. Here the data are built from **known** features, so recovery can be measured.

![benchmark](docs/benchmark.png)

## What is implemented

| module | contents |
|---|---|
| `model.py` | one-layer transformer (width 128, 4 heads, 512 ReLU neurons); many copies trained at once |
| `grok.py` | full-batch AdamW, separate weight decay and training fraction for each copy |
| `fourier.py` | Fourier analysis of embeddings, logits and neurons; restricted and excluded loss; causal ablations |
| `sae.py` | L1 and TopK autoencoders on synthetic superposed features, scored against the truth |

## Results (`docs/results.json`)

### (a, b) Memorise first, understand later

Trained on 30% of all pairs, five networks reach 100% training accuracy within 200 steps. Held-out accuracy passes 95%
only at steps **3,600 to 8,200**, and every network ends at 100%.

The jump is not as sudden as it looks. The loss using only the network's key frequencies falls steadily well before
held-out accuracy jumps, so the general solution is being built while the network still looks like pure memorisation.

### (c, d) The algorithm is trigonometry

The networks represent numbers as a few waves cos(2πka/113) and sin(2πka/113), and add by rotating.

| seed | key frequencies | logits explained by cos(2πk(a+b−c)/113) | accuracy, key frequencies removed |
|---|---|---|---|
| 0 | 1, 33, 44, 48 | 98.3% | 0.9% |
| 1 | 20, 32, 39, 41 | 98.3% | 0.9% |
| 2 | 19, 30, 40, 55 | 97.7% | 1.3% |
| 3 | 18, 21, 23, 29, 46 | 94.8% | 1.1% |
| 4 | 4, 9, 24 | 98.6% | 1.4% |

* **Necessary:** removing 3–5 of 56 frequencies from the number embeddings takes accuracy from 100% to chance (0.9%).
* **Sufficient:** keeping *only* those frequencies leaves 100%.
* **Control:** removing the same number of other frequencies changes nothing.
* 58–86% of MLP neurons respond to essentially one frequency, and in every case it is a key one.
* The algorithm is the same each time; the frequencies differ from seed to seed.

### (e) What makes a network grok?

3 seeds each, at most 20,000 steps:

| weight decay (30% of pairs) | 0 | 0.1 | 0.3 | 1 | 3 |
|---|---|---|---|---|---|
| networks that generalised | 0/3 | 0/3 | 1/3 | 3/3 | 3/3 |
| typical step | | | 14,000 | 6,250 | 1,500 |

| share of pairs trained on (weight decay 1) | 15% | 20% | 25% | 30% | 40% | 50% |
|---|---|---|---|---|---|---|
| networks that generalised | 0/3 | 0/3 | 2/3 | 3/3 | 3/3 | 3/3 |

All 30 networks fit their training data perfectly. Without enough weight decay or data, that is all they do.

### (f) Do sparse autoencoders find the real features?

256 true features are packed into 64 dimensions. A feature counts as recovered at cosine similarity above 0.9:

| active features per input | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| L1 penalty, recovered | 99.7% | 98.7% | 99.1% | 91.3% | **4.2%** | 0% |
| TopK, recovered | 94.8% | 98.6% | 98.3% | 98.0% | **95.1%** | 0% |

**Good reconstruction does not mean real features.** With 8 active features, one seed, varying only the L1 penalty:

| L1 penalty | variance explained | true features recovered |
|---|---|---|
| 0.03 | **99.8%** | **0.4%** |
| 0.1 | 98% | 0% |
| 0.3 | 85% | 83% |
| 0.5 | 78% | **93%** |
| 1.5 | 39% | 74% |

On real models only the middle column can be seen, and here it points the wrong way.

Size matters too. With 4 active features, an autoencoder with 64 units recovers 21% of the features, 128 recover 46%, and
256 or more recover all of them. Oversized ones simply leave units dead (74% at 1,024).

## Honest caveats

* The recovery table picks the best penalty or K **using the true features**. Nobody can do that on a real model, so
  these numbers are an upper limit.
* At 16 active features the best L1 penalty was the largest one tried in two of three seeds. It already explained
  under half the variance, but a larger one might recover slightly more.
* The SAE data match the method's assumptions: features are linear, independent and sparse. Real features may not be.
* The grokking analysis reproduces Nanda et al. (2023) on their task. A clean algorithm in a tiny network is no
  evidence that large models are this legible.
* "Did not generalise" means within 20,000 steps. One network at weight decay 0.3 had reached 93% when it stopped.
* Key frequencies are chosen by a threshold on the logits, on the same network that is then ablated.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                                    # 10 tests, ~10 s on CPU
python -m mechlab benchmark                  # ~100 min on a laptop GPU
python -m mechlab benchmark --only grok      # panels a–d, ~6 min
python -m mechlab benchmark --quick          # smoke test
```

```python
from mechlab import sae

data = sae.Features(G=64, n=24, l0=2, seed=0)                              # 64 known features in 24 dimensions
models = sae.train_sae(data, l1=[0.1, 0.0], k=[0, 4], m=64, steps=1500)    # an L1 and a TopK autoencoder at once
for name, r in zip(("L1", "TopK"), sae.score(models, data)):
    print(name, "recovered", round(r["recovered"], 2), " unexplained variance", round(r["fvu"], 3))
```

The tests check:
* the Fourier basis is orthonormal, and the analysis finds an algorithm and a neuron planted by hand;
* networks trained together do not affect each other;
* synthetic features have the requested sparsity, TopK keeps at most K units, and a perfect dictionary scores perfectly.

## References

* A. Power et al. (2022), *Grokking: generalization beyond overfitting on small algorithmic datasets*.
* N. Nanda et al. (2023), *Progress measures for grokking via mechanistic interpretability*.
* N. Elhage et al. (2022), *Toy models of superposition*.
* T. Bricken et al. (2023), *Towards monosemanticity*.
* L. Gao et al. (2024), *Scaling and evaluating sparse autoencoders* (TopK).

MIT license.
