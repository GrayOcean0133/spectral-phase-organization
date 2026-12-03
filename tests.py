"""Mathematical correctness checks.  Run with:  python tests.py

Seven required checks:
  1. trainable parameter count is exactly 38
  2. hand-written backward pass matches central-difference gradients
  3. the network learns the red/blue boundary (independent test set)
  4. the FFT of a real signal is conjugate-symmetric
  5. IFFT restores the original time series
  6. observing / not observing produces identical training
  7. every recorded time step is aligned (params, grads, states, probes)

plus a few supporting invariants (dataset rule, softmax/loss consistency,
stability with normalisation disabled, phase-similarity row ordering).
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace

import numpy as np

import fourier
from config import Config
from dataset import encode, make_dataset, margin
from network import MLP
from train import predictions, run_training

CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


def _short_cfg(**kwargs) -> Config:
    base = dict(steps=200, observe=True, viz="none")
    base.update(kwargs)
    return replace(Config(), **base)


# ---------------------------------------------------------------- 1
@check
def check_parameter_count() -> None:
    cfg = Config()
    net = MLP(cfg, np.random.default_rng(0))
    expected = {"W1": (6, 3), "b1": (6, 1), "W2": (2, 6), "b2": (2, 1)}
    for name, shape in expected.items():
        actual = net.params()[name].shape
        assert actual == shape, f"{name}: expected {shape}, got {actual}"
        assert net.params()[name].dtype == np.float64, f"{name} is not float64"
    total = sum(int(np.prod(s)) for s in expected.values())
    assert total == 38, f"parameter count {total} != 38"
    assert net.count() == 38, f"net.count() = {net.count()} != 38"
    assert net.flat_params().size == 38


# ---------------------------------------------------------------- 2
@check
def check_numerical_gradient() -> None:
    cfg = Config()
    rng = np.random.default_rng(7)
    net = MLP(cfg, rng)

    for target in ([1.0, 0.0], [0.0, 1.0]):
        y = np.asarray(target)
        x = rng.uniform(-1.0, 1.0, 3)
        for _ in range(100):
            z1, _, _, _ = net.forward(x)
            if np.min(np.abs(z1)) > 1e-3:  # stay away from the ReLU kink
                break
            x = rng.uniform(-1.0, 1.0, 3)
        else:
            raise AssertionError("could not sample a point away from z1 == 0")

        _, grads, _ = net.loss_and_backward(x, y)
        analytic = net.gradients_flat(grads)
        flat = net.flat_params()

        eps = 1e-6
        numeric = np.empty_like(flat)
        for i in range(flat.size):
            plus = flat.copy()
            plus[i] += eps
            net.set_flat_params(plus)
            l_plus, _, _ = net.loss_and_backward(x, y)

            minus = flat.copy()
            minus[i] -= eps
            net.set_flat_params(minus)
            l_minus, _, _ = net.loss_and_backward(x, y)

            numeric[i] = (l_plus - l_minus) / (2.0 * eps)

        net.set_flat_params(flat)
        assert np.array_equal(net.flat_params(), flat), "parameter restore is not exact"

        scale = max(np.linalg.norm(analytic), np.linalg.norm(numeric), 1e-30)
        rel_error = float(np.linalg.norm(analytic - numeric) / scale)
        assert rel_error < 1e-7, f"relative gradient error {rel_error:.3e} >= 1e-7"


# ---------------------------------------------------------------- 3
@check
def check_learning() -> None:
    cfg = _short_cfg(steps=4000, observe=False)
    result = run_training(cfg, observe=False)
    net = result["net"]

    X_test, y_test = result["X_test"], result["y_test"]
    acc = result["summary"]["test_accuracy"]
    assert acc >= 0.95, f"test accuracy {acc:.4f} < 0.95"

    pred = predictions(net, X_test, cfg.normalize)
    # label convention: R > B -> [1, 0], so red (R - B > 0) is class index 0.
    rule = (margin(X_test) < 0).astype(np.int64)
    rule_acc = float(np.mean(pred == rule))
    assert rule_acc >= 0.95, f"agreement with sign(R - B) only {rule_acc:.4f}"

    assert result["summary"]["final_loss"] < result["summary"]["first_loss"], \
        "loss did not decrease"


# ---------------------------------------------------------------- 4
@check
def check_conjugate_symmetry() -> None:
    rng = np.random.default_rng(11)
    for T in (128, 257):
        s = rng.normal(size=T)
        err = fourier.conjugate_symmetry_error(s)
        assert err < 1e-10, f"T={T}: conjugate symmetry error {err:.3e}"

    result = run_training(_short_cfg(steps=128, observe=True, normalize=True), observe=True)
    err = fourier.conjugate_symmetry_error(result["traces"]["loss"])
    assert err < 1e-10, f"recorded loss: conjugate symmetry error {err:.3e}"


# ---------------------------------------------------------------- 5
@check
def check_ifft_roundtrip() -> None:
    rng = np.random.default_rng(13)
    for T in (128, 1000, 257):
        s = rng.normal(size=T)
        err = fourier.ifft_roundtrip_error(s)
        assert err < 1e-12, f"T={T}: ifft roundtrip error {err:.3e}"

    result = run_training(_short_cfg(steps=128, observe=True), observe=True)
    err = fourier.ifft_roundtrip_error(result["traces"]["W1"][:, 0, 0])
    assert err < 1e-12, f"recorded W1[0,0]: ifft roundtrip error {err:.3e}"


# ---------------------------------------------------------------- 6
@check
def check_observer_equivalence() -> None:
    cfg = _short_cfg(steps=400, observe=True)
    with_obs = run_training(cfg, observe=True)
    without_obs = run_training(cfg, observe=False)

    assert with_obs["traces"] is not None
    assert without_obs["traces"] is None

    for name, _ in MLP.param_spec():
        a = with_obs["net"].params()[name]
        b = without_obs["net"].params()[name]
        assert np.array_equal(a, b), f"{name} differs when observation is disabled"
    assert with_obs["summary"]["final_loss"] == without_obs["summary"]["final_loss"]


# ---------------------------------------------------------------- 7
@check
def check_time_alignment() -> None:
    cfg = _short_cfg(steps=200, observe=True)
    result = run_training(cfg, observe=True)
    tr = result["traces"]
    T = cfg.steps

    assert tr["loss"].shape == (T,)
    assert tr["step"].tolist() == list(range(T))
    for name, shape in MLP.param_spec():
        assert tr[name].shape == (T + 1,) + shape, f"{name} trace shape {tr[name].shape}"
    for name, shape in MLP.grad_spec():
        assert tr[name].shape == (T,) + shape, f"{name} trace shape {tr[name].shape}"

    net = MLP(cfg, np.random.default_rng(0))
    pairs = (("W1", "dW1"), ("b1", "db1"), ("W2", "dW2"), ("b2", "db2"))

    for t in range(T):
        for param, grad in pairs:
            expected = tr[param][t] - cfg.learning_rate * tr[grad][t]
            assert np.array_equal(expected, tr[param][t + 1]), \
                f"{param} update at t={t} is misaligned"
            net.load_params({n: tr[n][t] for n, _ in MLP.param_spec()})
            _, _, _, p = net.forward(tr["X"][t])
            assert np.array_equal(p, tr["p"][t]), f"p at t={t} does not match forward"

    for t in range(0, T, 37):
        net.load_params({n: tr[n][t] for n, _ in MLP.param_spec()})
        z1, a1, z2, p = net.forward(tr["X"][t])
        assert np.array_equal(z1, tr["z1"][t]), f"z1 at t={t}"
        assert np.array_equal(a1, tr["a1"][t]), f"a1 at t={t}"
        assert np.array_equal(z2, tr["z2"][t]), f"z2 at t={t}"
        assert np.array_equal(p, tr["p"][t]), f"p at t={t}"

        loss, grads, cache = net.loss_and_backward(tr["X"][t], tr["label"][t])
        assert loss == tr["loss"][t], f"loss at t={t}: {loss} != {tr['loss'][t]}"
        assert np.array_equal(cache["delta2"], tr["delta2"][t]), f"delta2 at t={t}"
        assert np.array_equal(cache["delta1"], tr["delta1"][t]), f"delta1 at t={t}"
        for name, _ in MLP.grad_spec():
            assert np.array_equal(grads[name], tr[name][t]), f"{name} at t={t}"

        net.load_params({n: tr[n][t + 1] for n, _ in MLP.param_spec()})
        for j, probe in enumerate(tr["probe_X"]):
            _, _, _, p_probe = net.forward(probe)
            assert np.array_equal(p_probe, tr["probe_p"][t + 1, j]), \
                f"probe {j} at t+1={t + 1}"

    # probe index 0 belongs to the initial parameters
    net.load_params({n: tr[n][0] for n, _ in MLP.param_spec()})
    for j, probe in enumerate(tr["probe_X"]):
        _, _, _, p_probe = net.forward(probe)
        assert np.array_equal(p_probe, tr["probe_p"][0, j]), f"initial probe {j}"


# ---------------------------------------------------------------- extras
@check
def check_dataset_rule() -> None:
    rng = np.random.default_rng(3)
    X, y = make_dataset(500, rng)
    red = X[:, 0] > X[:, 2]
    assert np.all(X[:, 0] != X[:, 2]), "R == B sample was not excluded"
    assert np.all(y[red] == np.array([1.0, 0.0]))
    assert np.all(y[~red] == np.array([0.0, 1.0]))
    assert np.all(X >= 0) and np.all(X <= 255)

    enc = encode(X, normalize=True)
    assert np.array_equal(enc, X.astype(np.float64) / 255.0), "normalisation is not x/255"
    assert np.array_equal(encode(X, normalize=False), X.astype(np.float64))


@check
def check_softmax_and_loss() -> None:
    cfg = Config()
    rng = np.random.default_rng(17)
    net = MLP(cfg, rng)
    x = rng.uniform(-1.0, 1.0, 3)
    for y in ([1.0, 0.0], [0.0, 1.0]):
        loss, _, cache = net.loss_and_backward(x, np.asarray(y))
        p = cache["p"]
        assert abs(float(p.sum()) - 1.0) < 1e-15, f"softmax sum {p.sum()}"
        manual = -np.log(p[int(np.argmax(y))])
        assert abs(loss - manual) < 1e-12, f"loss {loss} != -log p_c {manual}"


@check
def check_unnormalised_stays_finite() -> None:
    cfg = _short_cfg(steps=50, normalize=False, observe=False)
    result = run_training(cfg, observe=False)
    for name, values in result["net"].params().items():
        assert np.all(np.isfinite(values)), f"{name} became non-finite without normalisation"


@check
def check_phase_ordering() -> None:
    """Rows are reordered by phase coherence: a permutation, deterministic, tidy."""
    from analysis import circular

    T = 256
    t = np.arange(T, dtype=np.float64)
    rng = np.random.default_rng(23)
    spectra = []
    # rows 0-2 and 3-5 are scaled copies of one base signal (same phase, |s| = 1)
    for base in (np.sin(2 * np.pi * 3 * t / T), np.cos(2 * np.pi * 11 * t / T)):
        for scale in (1.0, 2.5, 0.4):
            spectra.append(scale * base + 0.01 * rng.normal(size=T))
    for _ in range(3):
        spectra.append(rng.normal(size=T))  # incoherent rows

    display = fourier.shift(fourier.fft_full(np.stack(spectra, axis=1))).T  # (C, T)
    k = fourier.frequency_index(T)

    order = circular.phase_order(circular.phase_coherence(display, k))
    assert sorted(order.tolist()) == list(range(display.shape[0])), "not a permutation"
    again = circular.phase_order(circular.phase_coherence(display, k))
    assert np.array_equal(order, again), "ordering is not deterministic"

    for start in (0, 3):
        block = sorted(int(np.flatnonzero(order == row)[0]) for row in range(start, start + 3))
        assert block == list(range(block[0], block[0] + 3)), \
            f"coherent rows {start}..{start + 2} were split across the order: {block}"


@check
def check_analysis_math() -> None:
    """Coherence, circular statistics and the view transforms are well formed."""
    from analysis import circular, observables, spectral

    T = 128
    t = np.arange(T, dtype=np.float64)
    rng = np.random.default_rng(31)
    base = np.sin(2 * np.pi * 5 * t / T) + 0.05 * rng.normal(size=T)
    mat = np.stack([base, 2.0 * base, rng.normal(size=T)], axis=1)  # (T, 3)
    F, k = observables.spectrum(mat)

    sim = circular.phase_coherence(F, k)
    assert np.allclose(np.diag(sim), 1.0), "self-coherence is not 1"
    assert np.allclose(sim, sim.T), "coherence is not symmetric"
    assert np.isclose(sim[0, 1], 1.0, atol=1e-9), "identical phase, opposite scale"
    assert sim.min() >= -1.0 and sim.max() <= 1.0 + 1e-12

    masked = circular.phase_coherence(F, k, tau=1e-2)
    assert masked.shape == sim.shape and np.all(np.isfinite(masked))

    order = circular.phase_order(sim)
    assert circular.adjacent_coherence(sim, order) >= circular.adjacent_coherence(
        sim, np.arange(3)
    )
    part = circular.cluster_partition(sim, threshold=0.99)
    assert part[0] == part[1], "coherent pair was split"
    assert circular.adjusted_rand(part, part) == 1.0
    assert circular.adjusted_rand(part, np.array([1, 2, 3])) < 0.5
    assert 0.0 <= circular.normalized_mutual_info(part, np.array([1, 2, 3])) <= 1.0

    res = circular.mean_resultant(F, k)
    assert res.shape == (3,) and np.all(res <= 1.0 + 1e-12) and np.all(res >= 0.0)
    assert circular.rayleigh_pvalue(1.0, 100) < 1e-3
    assert circular.rayleigh_pvalue(0.0, 100) > 0.5

    ent = spectral.spectral_entropy(F, k)
    pen = spectral.phase_entropy(F, k)
    assert ent.shape == (3,) and np.all(ent >= 0.0) and np.all(ent <= 1.0 + 1e-12)
    assert pen.shape == (3,) and np.all(pen >= 0.0) and np.all(pen <= 1.0 + 1e-12)

    report = spectral.singular_report(F)
    assert 1.0 <= report["r_eff"] <= 3.0 + 1e-9
    assert np.allclose(report["cumulative_energy"][-1], 1.0)

    # views: length and moments
    assert observables.apply_view(mat, "raw") is mat
    assert observables.apply_view(mat, "diff1").shape == (T - 1, 3)
    zs = observables.apply_view(mat, "zscore")
    assert np.allclose(zs.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(zs.std(axis=0), 1.0, atol=1e-12)
    detr = observables.apply_view(mat, "detrend")
    assert detr.shape == mat.shape
    slope = (np.arange(T) * detr[:, 0]).sum()  # no residual linear trend
    assert abs(slope) < 1e-6 * np.abs(detr).sum()

    centers, ranks = spectral.effective_rank_over_time(mat, window=64, hop=32)
    assert centers.shape == ranks.shape and centers.size == 3
    assert np.all(ranks >= 1.0) and np.all(ranks <= 3.0 + 1e-9)

    # functional layer is the probe margin and sums to one class pair
    probe = np.zeros((5, 2, 2))
    probe[:, 0, 0] = np.linspace(0.0, 1.0, 5)
    probe[:, 0, 1] = 1.0 - probe[:, 0, 0]
    probe[:, 1, :] = 0.5
    labels, groups, margins = observables.functional_matrix({"probe_p": probe})
    assert labels == ["probe0", "probe1"] and groups == ["probe", "probe"]
    assert np.allclose(margins[:, 0], np.linspace(-1.0, 1.0, 5))
    assert np.allclose(margins[:, 1], 0.0)


@check
def check_unit_permutation() -> None:
    """Relabelling the hidden units is an exact symmetry: same reduced features."""
    from analysis import ensemble

    cfg = _short_cfg(steps=300)
    base = ensemble.features_for(cfg, {"kind": "base", "value": "default"})
    permuted = ensemble.features_for(
        cfg, {"kind": "unit_perm", "value": "cyclic", "permute_units": [1, 2, 3, 4, 5, 0]}
    )
    assert abs(base["r_eff"] - permuted["r_eff"]) < 1e-9, "effective rank changed"
    assert base["n_clusters"] == permuted["n_clusters"], "cluster count changed"
    assert base["cluster_sizes"] == permuted["cluster_sizes"], "cluster sizes changed"
    assert abs(base["adjacent_coherence"] - permuted["adjacent_coherence"]) < 1e-9


def main() -> int:
    failures = []
    for fn in CHECKS:
        name = fn.__name__.replace("check_", "")
        started = time.perf_counter()
        try:
            fn()
        except AssertionError as exc:
            failures.append(name)
            print(f"[FAIL] {name}: {exc}")
        else:
            print(f"[PASS] {name}  ({time.perf_counter() - started:.2f}s)")

    total = len(CHECKS)
    print(f"\n{total - len(failures)}/{total} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
