"""Training loop with per-step recording.

Only fixed-learning-rate single-sample SGD is used.  Nothing here is vectorised
over the batch dimension: one sample, one forward pass, one backward pass, one
update, per step.

Index convention (see ``observer.py`` for the full statement)
------------------------------------------------------------
    t: 0 .. T-1
    params[t] --forward--> states[t] --backward--> grads[t] --update--> params[t+1]

The recorder stores ``params[t]`` as the state before update ``t`` and writes
``params[t+1]`` right after the update, so no time step can be misaligned.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config import Config
from dataset import encode, make_train_test, seed_streams
from network import MLP
from observer import Recorder


def predictions(net: MLP, X_raw: np.ndarray, normalize: bool) -> np.ndarray:
    X = encode(X_raw, normalize)
    out = np.empty(len(X), dtype=np.int64)
    for i, x in enumerate(X):
        _, _, _, p = net.forward(x)
        out[i] = int(np.argmax(p))
    return out


def accuracy(net: MLP, X_raw: np.ndarray, y: np.ndarray, normalize: bool) -> float:
    return float(np.mean(predictions(net, X_raw, normalize) == np.argmax(y, axis=1)))


def run_training(
    cfg: Config,
    observe: bool | None = None,
    progress: bool = False,
    label_seed: int | None = None,
    permute_units: np.ndarray | None = None,
) -> dict:
    """Run ``cfg.steps`` single-sample SGD steps and return the full history.

    ``label_seed`` and ``permute_units`` exist only for control experiments and
    leave the default trajectory untouched.  ``label_seed`` shuffles the labels
    across the training inputs (destroying the task while keeping the data);
    ``permute_units`` relabels the hidden units of the initial network
    consistently, which is an exact symmetry of the architecture.
    """
    observe = cfg.observe if observe is None else bool(observe)

    init_ss, _, _, order_ss = seed_streams(cfg)
    X_train, y_train, X_test, y_test = make_train_test(cfg)
    if label_seed is not None:
        shuffle = np.random.default_rng(label_seed).permutation(len(y_train))
        y_train = y_train[shuffle]
    x_train = encode(X_train, cfg.normalize)

    net = MLP(cfg, np.random.default_rng(init_ss))
    if permute_units is not None:
        perm = np.asarray(permute_units, dtype=np.int64).ravel()
        net.W1 = net.W1[perm]
        net.b1 = net.b1[perm]
        net.W2 = net.W2[:, perm]
    recorder = Recorder(cfg, net) if observe else None
    if recorder is not None:
        recorder.record_initial(net)

    order_rng = np.random.default_rng(order_ss)
    order = order_rng.permutation(len(x_train))
    position = 0

    first_loss = float("nan")
    last_loss = float("nan")
    report_every = max(1, cfg.steps // 10)

    for t in range(cfg.steps):
        if position == len(order):
            order = order_rng.permutation(len(x_train))
            position = 0
        i = int(order[position])
        position += 1

        x = x_train[i]
        y = y_train[i]
        loss, grads, cache = net.loss_and_backward(x, y)
        if t == 0:
            first_loss = loss

        if recorder is not None:
            recorder.record_step(t, x, cache, grads, loss, y)

        net.apply_update(grads, cfg.learning_rate)

        if recorder is not None:
            recorder.record_update(t, net)

        last_loss = loss

        if progress and ((t + 1) % report_every == 0 or t + 1 == cfg.steps):
            print(f"step {t + 1:>7d}/{cfg.steps}  loss={loss:.6f}", flush=True)

    summary = {
        "seed": cfg.seed,
        "steps": cfg.steps,
        "learning_rate": cfg.learning_rate,
        "batch_size": cfg.batch_size,
        "dtype": cfg.dtype,
        "normalize": cfg.normalize,
        "init": cfg.init,
        "n_train": cfg.n_train,
        "n_test": cfg.n_test,
        "param_count": net.count(),
        "observe": observe,
        "first_loss": first_loss,
        "final_loss": last_loss,
        "train_accuracy": accuracy(net, X_train, y_train, cfg.normalize),
        "test_accuracy": accuracy(net, X_test, y_test, cfg.normalize),
        "probe_inputs": [list(p) for p in cfg.probe_inputs],
        "label_seed": label_seed,
        "unit_permutation": None if permute_units is None else [int(v) for v in permute_units],
    }

    return {
        "net": net,
        "traces": recorder.traces() if recorder is not None else None,
        "summary": summary,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
    }


def save_traces(traces: dict[str, np.ndarray], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **traces)
    return path


def save_summary(summary: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return path
