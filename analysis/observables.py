"""What counts as the system state, and the time views we compare.

Two observation layers are built from one ``traces`` dict:

``mechanistic``
    104 channels -- every weight and bias, every gradient, every node state
    (``X, z1, a1, z2, p, delta1, delta2``) and the loss.  Index aligned, no
    resampling: parameters are recorded ``T+1`` long and truncated to ``T``
    exactly as in ``visualize``.

``functional``
    the 8 fixed probe colours, reduced to one number each: the margin
    ``p(red) - p(blue)``.  The two probabilities of a probe sum to 1, so the
    margin is the only independent part, and the recorder already stores it at
    every step.  This layer describes *what the network computes*; the
    mechanistic layer describes *how it stores it*.

Four time views are derived from either layer.  ``raw`` is always kept as the
reference; the other three are additional views, never replacements:

    raw      x(t)
    detrend  x(t) - least-squares line
    diff1    x(t+1) - x(t)
    zscore   (x(t) - mean) / std        per channel
"""

from __future__ import annotations

import numpy as np

import fourier
from network import MLP

NODE_SPEC: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("X", (3,)),
    ("z1", (6,)),
    ("a1", (6,)),
    ("z2", (2,)),
    ("p", (2,)),
    ("delta1", (6,)),
    ("delta2", (2,)),
    ("loss", ()),
)

VIEWS: tuple[str, ...] = ("raw", "detrend", "diff1", "zscore")


def _expand(name: str, arr: np.ndarray):
    arr = np.asarray(arr)
    if arr.ndim == 1:
        yield name, arr
        return
    for idx in np.ndindex(arr.shape[1:]):
        yield name + "".join(f"[{i}]" for i in idx), arr[(slice(None),) + idx]


def channel_groups(traces: dict[str, np.ndarray]):
    """Yield ``(group, [(label, series), ...])`` for every recorded channel."""
    for name, _ in MLP.param_spec():
        yield name, list(_expand(name, traces[name]))
    for name, _ in MLP.grad_spec():
        yield name, list(_expand(name, traces[name]))
    for name, _ in NODE_SPEC:
        yield name, list(_expand(name, traces[name]))


def all_channels(traces: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    return [item for _, items in channel_groups(traces) for item in items]


def channel_matrix(
    traces: dict[str, np.ndarray]
) -> tuple[list[str], list[str], np.ndarray]:
    """Stack the 104 mechanistic channels into ``(T, C)``."""
    labels: list[str] = []
    row_groups: list[str] = []
    series: list[np.ndarray] = []
    for group, items in channel_groups(traces):
        for label, values in items:
            labels.append(label)
            row_groups.append(group)
            series.append(np.asarray(values, dtype=np.float64))
    T = min(s.size for s in series)
    return labels, row_groups, np.stack([s[:T] for s in series], axis=1)


def functional_matrix(
    traces: dict[str, np.ndarray]
) -> tuple[list[str], list[str], np.ndarray]:
    """Probe margins ``p(red) - p(blue)`` for the 8 fixed probes, ``(T+1, 8)``."""
    probe_p = np.asarray(traces["probe_p"], dtype=np.float64)  # (T+1, n_probe, 2)
    margins = probe_p[:, :, 0] - probe_p[:, :, 1]
    labels = [f"probe{j}" for j in range(margins.shape[1])]
    groups = ["probe"] * margins.shape[1]
    return labels, groups, margins


def apply_view(mat: np.ndarray, view: str) -> np.ndarray:
    """Return one of :data:`VIEWS`; ``raw`` returns the input untouched."""
    mat = np.asarray(mat, dtype=np.float64)
    if view == "raw":
        return mat
    if view == "diff1":
        return np.diff(mat, axis=0)
    if view == "detrend":
        t = np.arange(mat.shape[0], dtype=np.float64)
        t -= t.mean()
        slope = (t[:, None] * mat).sum(axis=0) / float((t * t).sum())
        return mat - t[:, None] * slope - mat.mean(axis=0)
    if view == "zscore":
        scale = mat.std(axis=0)
        scale[scale == 0.0] = 1.0
        return (mat - mat.mean(axis=0)) / scale
    raise ValueError(f"unknown view: {view!r}")


def spectrum(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Full DFT along time: ``(T, C)`` -> complex ``(C, K)`` and bin indices ``k``."""
    mat = np.asarray(mat, dtype=np.float64)
    shifted = fourier.shift(fourier.fft_full(mat))  # (K, C), display order
    return np.ascontiguousarray(shifted.T), fourier.frequency_index(mat.shape[0])
