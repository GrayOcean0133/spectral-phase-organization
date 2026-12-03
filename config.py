"""Experiment configuration for NBLH.

A single :class:`Config` instance fully determines a run.  Any field can be
overridden from a JSON file (``main.py --config``) or from the command line.
Invalid values fail in ``__post_init__`` before any computation starts.

Only ``float64`` and ``batch_size = 1`` are accepted: the experiment is a
hand-written single-sample SGD on a 3-6-2 network, not a general trainer.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np

# Fixed probe inputs.  They never take part in training or parameter updates;
# they are only forwarded after every update so that the evolution caused by
# the parameters can be separated from the evolution caused by the sample.
# Each probe has R != B, so the colour rule is defined for it.
DEFAULT_PROBE_INPUTS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0),
    (0, 0, 255),
    (200, 0, 50),
    (50, 0, 200),
    (128, 255, 0),
    (0, 255, 128),
    (255, 128, 128),
    (128, 128, 255),
)


@dataclass
class Config:
    # --- optimisation -----------------------------------------------------
    seed: int = 42
    learning_rate: float = 0.01
    steps: int = 10_000
    batch_size: int = 1
    dtype: str = "float64"

    # --- data -------------------------------------------------------------
    normalize: bool = True  # x = RGB / 255 before the network
    n_train: int = 2048
    n_test: int = 2000

    # --- initialisation ---------------------------------------------------
    init: str = "he_normal"  # "he_normal" | "xavier_uniform"

    # --- observer ---------------------------------------------------------
    observe: bool = True
    probe_inputs: tuple[tuple[int, int, int], ...] = DEFAULT_PROBE_INPUTS

    # --- complex-frequency window ----------------------------------------
    stft: bool = False
    stft_window: int = 256
    stft_hop: int = 128

    # --- output -----------------------------------------------------------
    out_dir: str = "runs/default"
    viz: str = "all"  # "none" | "heatmaps" | "all"

    def __post_init__(self) -> None:
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative int")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be a finite positive number")
        if not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError("steps must be an int >= 1")
        if self.batch_size != 1:
            raise ValueError("batch_size must be 1: the update rule is single-sample SGD")
        if np.dtype(self.dtype) != np.float64:
            raise ValueError("dtype must be 'float64'")
        if not isinstance(self.normalize, bool):
            raise ValueError("normalize must be a bool")
        if self.n_train < 1 or self.n_test < 1:
            raise ValueError("n_train and n_test must be >= 1")
        if self.init not in ("he_normal", "xavier_uniform"):
            raise ValueError(f"unknown init: {self.init!r}")
        if not isinstance(self.observe, bool):
            raise ValueError("observe must be a bool")
        if self.viz not in ("none", "heatmaps", "all"):
            raise ValueError(f"unknown viz mode: {self.viz!r}")
        if self.stft_window < 4 or self.stft_hop < 1:
            raise ValueError("stft_window must be >= 4 and stft_hop >= 1")
        self._validate_probes()

    def _validate_probes(self) -> None:
        probes = tuple(tuple(int(v) for v in p) for p in self.probe_inputs)
        if not probes:
            raise ValueError("probe_inputs must not be empty")
        for p in probes:
            if len(p) != 3:
                raise ValueError(f"probe {p!r} must have three components")
            if any(v < 0 or v > 255 for v in p):
                raise ValueError(f"probe {p!r} components must lie in 0..255")
            if p[0] == p[2]:
                raise ValueError(f"probe {p!r} must satisfy R != B")
        object.__setattr__(self, "probe_inputs", probes)

    @property
    def np_dtype(self) -> type[np.floating]:
        return np.float64

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown configuration key(s): {unknown}")
        data = dict(data)
        if "probe_inputs" in data:
            data["probe_inputs"] = tuple(
                tuple(int(v) for v in p) for p in data["probe_inputs"]
            )
        return cls(**data)

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
