"""Entropies and low-rank structure of the complex spectrum.

All functions take a spectrum ``F`` of shape ``(channels, bins)`` from
``observables.spectrum``.  Nothing is smoothed or rescaled: the entropies are
computed on the power spectrum as recorded, and the SVD is the plain complex
SVD of the spectrum matrix.

Effective rank
--------------
    p_i = sigma_i**2 / sum_j sigma_j**2
    r_eff = exp(-sum_i p_i log p_i)

is the perplexity of the singular-value energy distribution: 1 when a single
mode carries everything, ``C`` when all ``C`` channels are equally important.
It is a convenient scalar for "how many modes do these 104 channels really
use", and it can be tracked over time on sliding windows.
"""

from __future__ import annotations

import numpy as np

from .circular import bin_mask
from .observables import spectrum


def power(F: np.ndarray) -> np.ndarray:
    """``|F|**2`` (the periodogram, not normalised by length)."""
    return np.abs(np.asarray(F)) ** 2


def spectral_entropy(F: np.ndarray, k: np.ndarray, tau: float = 0.0) -> np.ndarray:
    """Shannon entropy of the power distribution over bins, normalised to [0, 1]."""
    keep = bin_mask(F, k, tau)
    p = power(np.asarray(F)[:, keep])
    total = p.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(total > 0.0, p / total, 1.0 / p.shape[1])
    nz = p > 0.0
    ent = -np.sum(np.where(nz, p * np.log(np.where(nz, p, 1.0)), 0.0), axis=1)
    return np.clip(ent / np.log(p.shape[1]), 0.0, 1.0)


def phase_entropy(
    F: np.ndarray, k: np.ndarray, tau: float = 0.0, n_bins: int = 16
) -> np.ndarray:
    """Amplitude-weighted entropy of the phase histogram, normalised to [0, 1].

    Each channel gets one histogram over ``[-pi, pi)``; bins are weighted by the
    amplitude so that near-zero bins cannot dominate the result.  ``1`` means a
    uniform phase distribution, ``0`` means every bin shares one phase.
    """
    keep = bin_mask(F, k, tau)
    Fk = np.asarray(F)[:, keep]
    amp = np.abs(Fk)
    phi = np.angle(Fk)
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    idx = np.clip(np.digitize(phi, edges) - 1, 0, n_bins - 1)
    hist = np.zeros((Fk.shape[0], n_bins), dtype=np.float64)
    for axis in range(Fk.shape[0]):
        np.add.at(hist[axis], idx[axis], amp[axis])
    total = hist.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(total > 0.0, hist / total, 1.0 / n_bins)
    nz = p > 0.0
    ent = -np.sum(np.where(nz, p * np.log(np.where(nz, p, 1.0)), 0.0), axis=1)
    return np.clip(ent / np.log(n_bins), 0.0, 1.0)


def effective_rank(singular: np.ndarray) -> float:
    """Perplexity of the singular-value energy distribution."""
    sv = np.asarray(singular, dtype=np.float64)
    sv = sv[sv > 0.0]
    if sv.size == 0:
        return 0.0
    p = sv**2 / np.sum(sv**2)
    return float(np.exp(-np.sum(p * np.log(p))))


def singular_report(F: np.ndarray) -> dict[str, object]:
    """Singular values, effective rank and cumulative energy of ``F``."""
    singular = np.linalg.svd(np.asarray(F), compute_uv=False)
    energy = singular**2
    total = float(energy.sum()) or 1.0
    return {
        "singular": singular,
        "r_eff": effective_rank(singular),
        "energy_share_top1": float(energy[0] / total) if energy.size else 0.0,
        "cumulative_energy": np.cumsum(energy) / total,
    }


def effective_rank_over_time(
    mat: np.ndarray, window: int = 512, hop: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """``r_eff`` of every complete window of ``mat`` (``(T, C)``).

    Returns ``(centers, r_eff)`` where ``centers`` are window midpoints in
    training steps.  No detrending is applied inside a window: this is the same
    spectrum, only computed locally.
    """
    mat = np.asarray(mat, dtype=np.float64)
    n_steps = mat.shape[0]
    if window < 8 or window > n_steps:
        raise ValueError(f"window {window} does not fit in {n_steps} steps")
    starts = np.arange(0, n_steps - window + 1, hop, dtype=np.int64)
    out = np.empty(starts.size, dtype=np.float64)
    for i, start in enumerate(starts):
        F, _ = spectrum(mat[start:start + window])
        out[i] = effective_rank(np.linalg.svd(F, compute_uv=False))
    centers = starts + window / 2.0
    return centers, out
