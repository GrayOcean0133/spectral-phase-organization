"""Circular statistics and clustering on phase coherence.

Everything here takes a complex spectrum ``F`` of shape ``(channels, bins)``
whose bin axis is already in display order (``fourier.shift``).  The DC bin is
located through ``k == 0`` and is never used for phase work: its phase is only
``0`` or ``pi`` (the sign of ``sum_t s(t)``), so keeping it would collapse every
row pair to ``sign_a * sign_b``.

Coherence
---------
    s(a,b) = sum_k A_a(k) A_b(k) cos(phi_a(k) - phi_b(k)) / sum_k A_a A_b

is the amplitude-weighted circular mean of the phase difference: it equals
``Re F_a . conj(F_b) / (|F_a| . |F_b|)`` bin by bin, lies in ``[-1, 1]``, and is
exactly ``1 - d`` for the circular distance ``d(a,b) = 1 - cos(dphi)`` the
literature recommends (``-pi`` and ``pi`` are the same phase, so the plain
Euclidean distance on ``phi`` is wrong).

Bins carrying no energy contribute neither to the numerator nor the
denominator, but their *phases* are still pure numerical noise.  ``tau`` drops
bins whose mean amplitude over channels is below ``tau`` times the strongest
bin's, which is what makes phase histograms and hard cut-offs meaningful;
``tau = 0`` keeps every bin except DC and reproduces the unmasked definition.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform


def bin_mask(F: np.ndarray, k: np.ndarray, tau: float = 0.0) -> np.ndarray:
    """Bins used for phase work: DC excluded, weak bins dropped when ``tau > 0``.

    The reference amplitude is taken after removing DC, so ``tau`` means
    "fraction of the strongest non-DC bin" and does not change its meaning when
    the drift (which is what makes DC huge) changes.
    """
    amp = np.abs(np.asarray(F))
    weight = amp.mean(axis=0)
    keep = np.asarray(k) != 0
    if tau > 0.0:
        reference = weight[keep].max() if keep.any() else 0.0
        keep = keep & (weight >= float(tau) * reference)
    if not keep.any():
        raise ValueError(f"tau={tau} removed every bin")
    return keep


def phase_coherence(F: np.ndarray, k: np.ndarray, tau: float = 0.0) -> np.ndarray:
    """Amplitude-weighted phase coherence matrix ``(C, C)`` in ``[-1, 1]``."""
    keep = bin_mask(F, k, tau)
    Fk = np.asarray(F)[:, keep]
    amp = np.abs(Fk)
    numerator = np.real(Fk @ Fk.conj().T)
    denominator = amp @ amp.T
    with np.errstate(invalid="ignore", divide="ignore"):
        sim = np.where(denominator > 0.0, numerator / denominator, 0.0)
    return np.clip(np.asarray(sim, dtype=np.float64), -1.0, 1.0)


def circular_distance(coherence: np.ndarray) -> np.ndarray:
    """``d = 1 - s``: zero for identical phase, two for anti-phase."""
    return np.clip(1.0 - np.asarray(coherence, dtype=np.float64), 0.0, 2.0)


def _tree(coherence: np.ndarray):
    dist = circular_distance(coherence)
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)
    return linkage(squareform(dist, checks=False), method="average", optimal_ordering=True)


def phase_order(coherence: np.ndarray) -> np.ndarray:
    """Permutation that puts coherent rows next to each other (deterministic)."""
    n_rows = coherence.shape[0]
    if n_rows < 3:
        return np.arange(n_rows)
    return np.asarray(leaves_list(_tree(coherence)), dtype=np.int64)


def cluster_partition(coherence: np.ndarray, threshold: float = 0.9) -> np.ndarray:
    """Hard partition at ``coherence >= threshold``; labels start at 1."""
    n_rows = coherence.shape[0]
    if n_rows < 2:
        return np.ones(n_rows, dtype=np.int64)
    labels = fcluster(_tree(coherence), t=float(1.0 - threshold), criterion="distance")
    return np.asarray(labels, dtype=np.int64)


def adjacent_coherence(coherence: np.ndarray, order: np.ndarray) -> float:
    """Mean coherence of neighbouring rows in ``order``."""
    if len(order) < 2:
        return float("nan")
    return float(np.mean([coherence[order[i], order[i + 1]] for i in range(len(order) - 1)]))


def mean_resultant(F: np.ndarray, k: np.ndarray, tau: float = 0.0) -> np.ndarray:
    """``|sum_k A e^{i phi}| / sum_k A`` per channel: circular concentration."""
    keep = bin_mask(F, k, tau)
    Fk = np.asarray(F)[:, keep]
    total = np.abs(Fk).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(total > 0.0, np.abs(Fk.sum(axis=1)) / total, 0.0)
    return np.asarray(out, dtype=np.float64)


def rayleigh_pvalue(resultant: float, n: int) -> float:
    """Approximate Rayleigh test p-value that a phase sample is uniform.

    ``Z = n * R**2`` with ``R`` the mean resultant length; the series expansion
    is the standard one for small ``Z`` and underflows to 0 for strong locking.
    """
    if n < 1:
        return 1.0
    z = n * float(resultant) ** 2
    if z > 40.0:
        return 0.0
    correction = (2.0 * z - z * z) / (4.0 * n)
    correction -= (24.0 * z - 132.0 * z * z + 76.0 * z**3 - 9.0 * z**4) / (288.0 * n * n)
    return float(min(1.0, max(0.0, np.exp(-z) * (1.0 + correction))))


def _contingency(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    table = np.zeros((ia.max() + 1, ib.max() + 1), dtype=np.float64)
    np.add.at(table, (ia, ib), 1.0)
    return table


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index: 1 for identical partitions, ~0 for independent ones."""
    table = _contingency(np.asarray(a), np.asarray(b))
    n = table.sum()
    if n < 2:
        return 1.0
    comb = lambda x: x * (x - 1.0) / 2.0  # noqa: E731
    sum_ij = comb(table).sum()
    sum_a = comb(table.sum(axis=1)).sum()
    sum_b = comb(table.sum(axis=0)).sum()
    expected = sum_a * sum_b / comb(n)
    maximum = 0.5 * (sum_a + sum_b)
    if maximum == expected:
        return 1.0
    return float((sum_ij - expected) / (maximum - expected))


def normalized_mutual_info(a: np.ndarray, b: np.ndarray) -> float:
    """Mutual information normalised by ``sqrt(H(a) H(b))``, in ``[0, 1]``."""
    table = _contingency(np.asarray(a), np.asarray(b))
    n = table.sum()
    if n < 2:
        return 1.0
    joint = table / n
    pa = joint.sum(axis=1)
    pb = joint.sum(axis=0)

    def entropy(p: np.ndarray) -> float:
        p = p[p > 0.0]
        return float(-np.sum(p * np.log(p)))

    ha, hb = entropy(pa), entropy(pb)
    if ha <= 0.0 or hb <= 0.0:
        return 1.0
    nz = joint > 0.0
    mi = float(np.sum(joint[nz] * np.log(joint[nz] / np.outer(pa, pb)[nz])))
    return float(max(0.0, min(1.0, mi / np.sqrt(ha * hb))))
