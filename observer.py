"""Time-axis recording.  Strictly read-only with respect to training.

The recorder never advances a random number generator, never writes to the
network and never takes part in the backward pass.  ``train.py`` only calls it
before/after the deterministic update, so enabling observation cannot change
the trajectory (verified bitwise in ``tests.py``).

Time-axis conventions (identical for every tensor, time is axis 0)
------------------------------------------------------------------
* ``params[name][t]``  : state *before* update ``t``; shape (T+1, ...).
                         ``params[name][0]`` is the initialisation and
                         ``params[name][T]`` is the state after the last update.
* ``grads[name][t]``   : gradient used by update ``t``; shape (T, ...).
* node states, loss, label, step: shape (T, ...), aligned with ``params[t]``.
* probe states: shape (T+1, n_probe, ...), index ``t`` is the state after
  update ``t-1`` (index 0 is the initialisation).

Invariants checked in ``tests.py``:
    params[t+1] == params[t] - lr * grads[t]        (bitwise)
    forward(params[t], X[t]) == (z1[t], a1[t], z2[t], p[t])
"""

from __future__ import annotations

import numpy as np

from config import Config
from dataset import encode
from network import MLP


class Recorder:
    """Pre-allocated history of every training step plus fixed probes."""

    def __init__(self, cfg: Config, net: MLP) -> None:
        self.cfg = cfg
        self.steps = cfg.steps
        self.dtype = cfg.np_dtype
        self.n_probes = len(cfg.probe_inputs)

        self.params: dict[str, np.ndarray] = {
            name: np.zeros((self.steps + 1,) + shape, dtype=self.dtype)
            for name, shape in MLP.param_spec()
        }
        self.grads: dict[str, np.ndarray] = {
            name: np.zeros((self.steps,) + shape, dtype=self.dtype)
            for name, shape in MLP.grad_spec()
        }

        n_in, n_hidden, n_out = MLP.N_IN, MLP.N_HIDDEN, MLP.N_OUT
        self.X = np.zeros((self.steps, n_in), dtype=self.dtype)
        self.z1 = np.zeros((self.steps, n_hidden), dtype=self.dtype)
        self.a1 = np.zeros((self.steps, n_hidden), dtype=self.dtype)
        self.z2 = np.zeros((self.steps, n_out), dtype=self.dtype)
        self.p = np.zeros((self.steps, n_out), dtype=self.dtype)
        self.delta1 = np.zeros((self.steps, n_hidden), dtype=self.dtype)
        self.delta2 = np.zeros((self.steps, n_out), dtype=self.dtype)
        self.loss = np.zeros(self.steps, dtype=self.dtype)
        self.label = np.zeros((self.steps, n_out), dtype=self.dtype)
        self.step = np.arange(self.steps, dtype=np.int64)

        self.probe_X = encode(np.asarray(cfg.probe_inputs), cfg.normalize)
        self.probe_z1 = np.zeros((self.steps + 1, self.n_probes, n_hidden), dtype=self.dtype)
        self.probe_a1 = np.zeros((self.steps + 1, self.n_probes, n_hidden), dtype=self.dtype)
        self.probe_z2 = np.zeros((self.steps + 1, self.n_probes, n_out), dtype=self.dtype)
        self.probe_p = np.zeros((self.steps + 1, self.n_probes, n_out), dtype=self.dtype)

    # -- recording -------------------------------------------------------
    def record_initial(self, net: MLP) -> None:
        for name, _ in MLP.param_spec():
            self.params[name][0] = net.params()[name]
        self._record_probes(0, net)

    def record_step(
        self,
        t: int,
        x: np.ndarray,
        cache: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        loss: float,
        y: np.ndarray,
    ) -> None:
        self.X[t] = x
        self.z1[t] = cache["z1"]
        self.a1[t] = cache["a1"]
        self.z2[t] = cache["z2"]
        self.p[t] = cache["p"]
        self.delta1[t] = cache["delta1"]
        self.delta2[t] = cache["delta2"]
        self.loss[t] = loss
        self.label[t] = y
        for name, _ in MLP.grad_spec():
            self.grads[name][t] = grads[name]

    def record_update(self, t: int, net: MLP) -> None:
        for name, _ in MLP.param_spec():
            self.params[name][t + 1] = net.params()[name]
        self._record_probes(t + 1, net)

    def _record_probes(self, t: int, net: MLP) -> None:
        for j in range(self.n_probes):
            z1, a1, z2, p = net.forward(self.probe_X[j])
            self.probe_z1[t, j] = z1
            self.probe_a1[t, j] = a1
            self.probe_z2[t, j] = z2
            self.probe_p[t, j] = p

    # -- export ----------------------------------------------------------
    def traces(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        out.update(self.params)
        out.update(self.grads)
        out.update(
            X=self.X,
            z1=self.z1,
            a1=self.a1,
            z2=self.z2,
            p=self.p,
            delta1=self.delta1,
            delta2=self.delta2,
            loss=self.loss,
            label=self.label,
            step=self.step,
            probe_X=self.probe_X,
            probe_z1=self.probe_z1,
            probe_a1=self.probe_a1,
            probe_z2=self.probe_z2,
            probe_p=self.probe_p,
        )
        return out
