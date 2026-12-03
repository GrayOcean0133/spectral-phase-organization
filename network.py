"""The 3-6-2 network, written out by hand.

Architecture
------------
    L1: 3 inputs          x      shape (3,)
    L2: 6 hidden units    W1 (6, 3), b1 (6, 1), ReLU
    L3: 2 output units    W2 (2, 6), b2 (2, 1), softmax

Trainable parameter count: 6*3 + 6 + 2*6 + 2 = 38.

Forward pass
------------
    z1 = W1 @ x + b1                (6,)
    a1 = max(0, z1)                 (6,)
    z2 = W2 @ a1 + b2               (2,)
    p  = softmax(z2)                (2,)
    L  = -sum(y * log(p))           scalar, y is one-hot

Backward pass (exact, no autodiff)
----------------------------------
    delta2 = p - y                  (2,)
    dW2    = delta2 @ a1.T          (2, 6)     == outer(delta2, a1)
    db2    = delta2                 (2, 1)
    delta1 = (W2.T @ delta2) * 1{z1 > 0}       (6,)
    dW1    = delta1 @ x.T           (6, 3)     == outer(delta1, x)
    db1    = delta1                 (6, 1)

Update (fixed learning rate, single sample)
-------------------------------------------
    w <- w - eta * dw,  b <- b - eta * db

The ReLU derivative is defined as 0 at z1 == 0; this convention is stated in
README.md and is the only non-smooth point.
"""

from __future__ import annotations

import numpy as np

from config import Config

PARAM_SPEC: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("W1", (6, 3)),
    ("b1", (6, 1)),
    ("W2", (2, 6)),
    ("b2", (2, 1)),
)

GRAD_SPEC: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("dW1", (6, 3)),
    ("db1", (6, 1)),
    ("dW2", (2, 6)),
    ("db2", (2, 1)),
)


def _log_softmax(z: np.ndarray) -> np.ndarray:
    """log softmax computed with the max-shift trick (mathematically exact)."""
    shifted = z - np.max(z)
    return shifted - np.log(np.sum(np.exp(shifted)))


class MLP:
    """Fully connected 3-6-2 network: ReLU hidden layer, softmax output."""

    N_IN = 3
    N_HIDDEN = 6
    N_OUT = 2

    def __init__(self, cfg: Config, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.dtype = cfg.np_dtype
        self.W1 = self._init_weights(rng, self.N_IN, self.N_HIDDEN)
        self.b1 = np.zeros((self.N_HIDDEN, 1), dtype=self.dtype)
        self.W2 = self._init_weights(rng, self.N_HIDDEN, self.N_OUT)
        self.b2 = np.zeros((self.N_OUT, 1), dtype=self.dtype)

    def _init_weights(self, rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
        if self.cfg.init == "he_normal":
            return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_out, fan_in)).astype(self.dtype)
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        return rng.uniform(-limit, limit, size=(fan_out, fan_in)).astype(self.dtype)

    # -- parameter bookkeeping -------------------------------------------
    @classmethod
    def param_spec(cls) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return PARAM_SPEC

    @classmethod
    def grad_spec(cls) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return GRAD_SPEC

    @classmethod
    def param_count(cls) -> int:
        return int(sum(int(np.prod(shape)) for _, shape in PARAM_SPEC))

    def count(self) -> int:
        return int(sum(a.size for a in self.params().values()))

    def params(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def params_copy(self) -> dict[str, np.ndarray]:
        return {name: arr.copy() for name, arr in self.params().items()}

    def load_params(self, arrays: dict[str, np.ndarray]) -> None:
        for name, shape in PARAM_SPEC:
            arr = np.asarray(arrays[name], dtype=self.dtype)
            if arr.shape != shape:
                raise ValueError(f"{name}: expected shape {shape}, got {arr.shape}")
            setattr(self, name, arr.copy())

    def flat_params(self) -> np.ndarray:
        return np.concatenate([self.params()[name].ravel() for name, _ in PARAM_SPEC])

    def set_flat_params(self, vector: np.ndarray) -> None:
        vector = np.asarray(vector, dtype=self.dtype).ravel()
        if vector.size != self.param_count():
            raise ValueError(f"expected {self.param_count()} values, got {vector.size}")
        offset = 0
        for name, shape in PARAM_SPEC:
            size = int(np.prod(shape))
            setattr(self, name, vector[offset:offset + size].reshape(shape).copy())
            offset += size

    # -- explicit forward ------------------------------------------------
    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (z1, a1, z2, p) for a single input column x of shape (3,)."""
        x = np.asarray(x, dtype=self.dtype).reshape(3)
        z1 = self.W1 @ x + self.b1[:, 0]
        a1 = np.maximum(z1, 0.0)
        z2 = self.W2 @ a1 + self.b2[:, 0]
        p = np.exp(_log_softmax(z2))
        return z1, a1, z2, p

    # -- explicit loss + backward ---------------------------------------
    def loss_and_backward(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[float, dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return (loss, gradients, cache) for one (x, y) pair.

        ``cache`` holds the recorded forward and backward node states.
        """
        x = np.asarray(x, dtype=self.dtype).reshape(3)
        y = np.asarray(y, dtype=self.dtype).reshape(2)

        z1 = self.W1 @ x + self.b1[:, 0]
        a1 = np.maximum(z1, 0.0)
        z2 = self.W2 @ a1 + self.b2[:, 0]
        log_p = _log_softmax(z2)
        p = np.exp(log_p)

        loss = float(-np.sum(y * log_p))

        delta2 = p - y
        dW2 = np.outer(delta2, a1)
        db2 = delta2.reshape(self.N_OUT, 1)
        delta1 = (self.W2.T @ delta2) * (z1 > 0.0).astype(self.dtype)
        dW1 = np.outer(delta1, x)
        db1 = delta1.reshape(self.N_HIDDEN, 1)

        grads = {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}
        cache = {"z1": z1, "a1": a1, "z2": z2, "p": p, "delta1": delta1, "delta2": delta2}
        return loss, grads, cache

    def gradients_flat(self, grads: dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([np.asarray(grads[name], dtype=self.dtype).ravel()
                               for name, _ in GRAD_SPEC])

    # -- parameter update ------------------------------------------------
    def apply_update(self, grads: dict[str, np.ndarray], learning_rate: float) -> None:
        """w <- w - eta * dw for every parameter, in place."""
        self.W1 -= learning_rate * grads["dW1"]
        self.b1 -= learning_rate * grads["db1"]
        self.W2 -= learning_rate * grads["dW2"]
        self.b2 -= learning_rate * grads["db2"]
