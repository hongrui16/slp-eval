# SLP Eval

Evaluation code for **Diagnosing Collapse in Sign Language Production** by Rui Hong and Jana Košecká.

[Paper on arXiv](https://arxiv.org/abs/2606.01643) · [PDF](https://arxiv.org/pdf/2606.01643) · [BibTeX](#citation)

Two models can have the same output distribution even if one assigns motions to the wrong sentences. This repository measures how much motions vary across clips and whether each motion is closer to its paired recording than to a shuffled recording. It also includes the motion autoencoder (MoAE) and a frame alignment check.

## Quick start

Use Python 3.10 or newer. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m slp_eval --demo
python -m unittest discover -s tests -v
```

The demo uses eight synthetic embeddings. The paired and reversed sets both have a diversity ratio of 1. Reversing the pairings increases the alignment ratio. A constant generator scores 0 on diversity and 1 on alignment.

## Score a test set

Use the same frozen encoder for both sets of clips. Match their row order by clip ID before exporting the embeddings. The CLI accepts an NPZ file with two finite real arrays, each shaped `[clips, features]`.

```python
import numpy as np

recorded = np.array([[0., 1.], [1., 1.], [3., 2.]])
generated = recorded * 0.8
np.savez("pairs.npz", generated=generated, recorded=recorded)
```

```bash
python -m slp_eval pairs.npz --seed 42
```

| Output | Definition |
| --- | --- |
| `rho_div` | Mean Euclidean distance between distinct generated clips divided by the corresponding mean for recordings |
| `rho_faith` | Mean generated-to-recorded distance for paired inputs divided by the mean after randomly permuting recordings |
| `fixed_points` | Number of recordings left in place by the shuffle |
| `rho_faith_ref` | Optional ratio of mean distances for recorded pairs with the same text and pairs with different texts |

The shuffle uses Python's seeded random generator and permits fixed points. To replay a particular assignment, include a zero-based `permutation` vector in the NPZ. To compute a reference, include `same_pairs` and `different_pairs` as integer arrays of shape `[pairs, 2]` indexing recorded clips. Construct these pairs according to the corpus protocol, including any cross-video restrictions. The API also accepts a separate reference pool through `slp_eval.reference_ratio`.

A zero denominator returns JSON `null`. Small samples can be sensitive to the permutation. Noise can increase diversity. A lower alignment ratio may reflect shared timing or pose. Neither score measures whether a signer understands an utterance. Compare models using the same corpus, test clips, preprocessing, shuffle and encoder.

## Train and use the optional motion autoencoder

Install a suitable PyTorch build (2.1 or newer). Prepare fixed-length sequences of pelvis-relative joint coordinates in the same order for all sets. The input shape is `[clips, frames, 44, 3]` or `[clips, frames, 132]`, with the pelvis first. The utility subtracts its position per frame. Use the original experiment's joint indices when starting with the same SMPL-X joint layout.

```python
upper = [0, 3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21] + list(range(22, 52))
```

Use only recorded training motions in `train.npy`. Save paired test sequences as `generated` and `recorded` in `motion_pairs.npz`. Train one encoder per corpus. The training recipe uses 200 frames per clip, a 256-dimensional bottleneck, AdamW, and position and velocity reconstruction losses. The implementation accepts up to 256 frames. Use uniform temporal sampling and avoid padding in the fixed-length CLI.

```bash
python -m slp_eval.encode train train.npy moae.pt --epochs 100 --batch-size 128
python -m slp_eval.encode encode motion_pairs.npz embeddings.npz --weights moae.pt
python -m slp_eval embeddings.npz
```

The CLI uses CUDA if available. Use `--device cpu` to override it. Training a new encoder can give different values from the published runs.

## Compare frames

For a single pair, save `generated` and `recorded` as matrices of shape `[frames, coordinates]` using the same units and joint order. Flatten 44 XYZ coordinates per frame to 132 values.

```bash
python -m slp_eval frame_pair.npz --frames --seed 42
```

The dynamic time warping (DTW) score is the mean Euclidean distance along the minimum total cost path. The diagonal baseline compares the common prefix at equal frame indices. Each is divided by the mean distance of 2,000 random frame pairs sampled with replacement within these same two clips. For multiple pairs, pass one shared `numpy.random.RandomState` as the seed to `slp_eval.frame_alignment` and average per-pair ratios.

## Scope

The repository includes the core distance metrics, a standalone MoAE training and encoding example, and tests. It omits datasets, licensed body models, trained weights, generator training and rendering. The demo runs without any of these assets.

## Citation

If you use this code or the diagnostic in your research, please cite our paper. The entry below uses the title of [arXiv v2](https://arxiv.org/abs/2606.01643v2).

```bibtex
@misc{hong2026conditionalcollapsesignlanguage,
  title         = {Conditional Collapse in Sign Language Production: A Diagnostic and a Coverage Argument},
  author        = {Rui Hong and Jana Košecká},
  year          = {2026},
  eprint        = {2606.01643},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2606.01643}
}
```
