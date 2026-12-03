"""Colour dataset: X = [R, G, B] with integer components in 0..255.

Label rule (the only supervision the network receives):

    R > B  ->  [1, 0]   (red class)
    R < B  ->  [0, 1]   (blue class)
    R = B  ->  excluded (no sample is generated for it)

``G`` is an irrelevant variable but must be kept in the input.

The continuous discriminant ``S(X) = R - B`` is *never* fed to the network and
is never used as a pre-computed feature.  :func:`margin` exists only for
evaluation/verification code.
"""

from __future__ import annotations

import numpy as np

from config import Config


def sample_colors(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` integer colours and drop every R == B tie by rejection."""
    if n < 1:
        raise ValueError("n must be >= 1")
    kept: list[np.ndarray] = []
    have = 0
    while have < n:
        draw = max(256, n - have)
        batch = rng.integers(0, 256, size=(draw, 3))
        batch = batch[batch[:, 0] != batch[:, 2]]
        kept.append(batch)
        have += len(batch)
    return np.concatenate(kept, axis=0)[:n].astype(np.int64)


def labels(X: np.ndarray) -> np.ndarray:
    """One-hot labels ``[1, 0]`` for R > B and ``[0, 1]`` for R < B."""
    X = np.asarray(X)
    y = np.zeros((len(X), 2), dtype=np.float64)
    red = X[:, 0] > X[:, 2]
    y[red] = (1.0, 0.0)
    y[~red] = (0.0, 1.0)
    return y


def encode(X: np.ndarray, normalize: bool) -> np.ndarray:
    """Integer RGB -> float64 network input, optionally divided by 255."""
    X = np.asarray(X, dtype=np.float64)
    if X.shape[-1] != 3:
        raise ValueError("colour input must have three components")
    return X / 255.0 if normalize else X.copy()


def margin(X: np.ndarray) -> np.ndarray:
    """Reference-only discriminant S(X) = R - B (never a network input)."""
    X = np.asarray(X)
    return X[:, 0].astype(np.float64) - X[:, 2].astype(np.float64)


def make_dataset(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    X = sample_colors(n, rng)
    return X, labels(X)


def seed_streams(cfg: Config) -> tuple[np.random.SeedSequence, ...]:
    """Children 0..3 of ``cfg.seed``: init, train data, test data, shuffle order.

    All randomness in a run is derived from these four streams, so no two
    purposes can accidentally share a stream.
    """
    return tuple(np.random.SeedSequence(cfg.seed).spawn(4))


def make_train_test(cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Independent train/test sets derived from the train and test streams."""
    _, train_ss, test_ss, _ = seed_streams(cfg)
    X_train, y_train = make_dataset(cfg.n_train, np.random.default_rng(train_ss))
    X_test, y_test = make_dataset(cfg.n_test, np.random.default_rng(test_ss))
    return X_train, y_train, X_test, y_test
