"""Distance statistics for motion embeddings and frame sequences."""

import random

import numpy as np
from scipy.spatial.distance import cdist, pdist


def _matrix(x, name, min_rows=1):
    x = np.asarray(x)
    if (x.ndim != 2 or x.shape[0] < min_rows or x.shape[1] == 0
            or x.dtype.kind not in "iuf" or not np.isfinite(x).all()):
        raise ValueError(f"{name} must be a finite real matrix with at least {min_rows} rows")
    return x.astype(np.float64, copy=False)


def _ratio(num, den):
    if den == 0:
        return None
    return float(num / den)


def _spread(x):
    # Stream large sets instead of storing all pairwise differences.
    if len(x) <= 4096:
        return float(pdist(x).mean())
    total = 0.0
    for i in range(0, len(x), 256):
        block = x[i:i + 256]
        total += pdist(block).sum() + cdist(block, x[i + len(block):]).sum()
    return float(total / (len(x) * (len(x) - 1) // 2))


def motion_scores(generated, recorded, *, seed=42, permutation=None):
    """Evaluate aligned [clip, feature] arrays in the same frozen feature space.

    A supplied permutation replaces the random shuffle. A zero denominator
    yields None. Permutations may contain fixed points.
    """
    x = _matrix(generated, "generated", 2)
    y = _matrix(recorded, "recorded", 2)
    if x.shape != y.shape:
        raise ValueError("Expected matching generated and recorded shapes")
    n = len(x)
    if permutation is None:
        permutation = list(range(n))
        random.Random(seed).shuffle(permutation)
    p = np.asarray(permutation)
    if p.dtype.kind not in "iu" or not np.array_equal(np.sort(p), np.arange(n)):
        raise ValueError("Expected one permutation of all clip indices")
    spread_x, spread_y = _spread(x), _spread(y)
    matched = float(np.linalg.norm(x - y, axis=1).mean())
    shuffled = float(np.linalg.norm(x - y[p], axis=1).mean())
    return dict(n=n, generated_spread=spread_x, recorded_spread=spread_y,
                paired_distance=matched, shuffled_distance=shuffled,
                fixed_points=int((p == np.arange(n)).sum()),
                rho_div=_ratio(spread_x, spread_y), rho_faith=_ratio(matched, shuffled))


def reference_ratio(recorded, same_pairs, different_pairs):
    """Compare recorded renditions using explicit [pair, 2] index arrays."""
    y = _matrix(recorded, "recorded", 2)

    def mean_distance(pairs):
        p = np.asarray(pairs)
        if (p.ndim != 2 or p.shape[1] != 2 or not len(p) or p.dtype.kind not in "iu"
                or p.min() < 0 or p.max() >= len(y) or (p[:, 0] == p[:, 1]).any()):
            raise ValueError("Expected nonempty pairs of distinct, in-range clip indices")
        return np.linalg.norm(y[p[:, 0]] - y[p[:, 1]], axis=1).mean()

    return _ratio(mean_distance(same_pairs), mean_distance(different_pairs))


def frame_alignment(first, second, *, seed=42, samples=2000):
    """DTW and diagonal costs relative to random frames of this same clip pair.

    Inputs are [frames, coordinates] with consistent joint order and units.
    The diagonal comparison covers only the common prefix for unequal lengths.
    Passing a shared numpy RandomState advances a single stream across pairs.
    """
    x = _matrix(first, "first")
    y = _matrix(second, "second")
    if x.shape[1] != y.shape[1] or samples < 1:
        raise ValueError("Expected equal coordinate counts and a positive sample count")
    costs = cdist(x, y)
    n, m = costs.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = costs[i-1, j-1] + min(acc[i-1, j-1], acc[i-1, j], acc[i, j-1])
    i, j, length = n, m, 0
    while i or j:
        # Resolve ties by increasing predecessor coordinates.
        _, i, j = min((acc[a, b], a, b) for a, b in
                      ((i-1, j-1), (i-1, j), (i, j-1)))
        length += 1
    rng = seed if isinstance(seed, np.random.RandomState) else np.random.RandomState(seed)
    baseline = float(costs[rng.randint(n, size=samples), rng.randint(m, size=samples)].mean())
    dtw = float(acc[n, m] / length)
    diag = float(costs.diagonal().mean())
    return dict(dtw=dtw, diagonal=diag, random_frames=baseline, path_length=length,
                dtw_over_random=_ratio(dtw, baseline), diag_over_random=_ratio(diag, baseline))
