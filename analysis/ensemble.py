"""Reduced feature vectors for repeated runs: the control ensemble.

One run is a single realisation: 10 000 steps of a driven stochastic process.
Every structure found in it has to survive the controls of the research brief,
and re-running is cheap (about 8 400 steps/s, so a full run takes ~1.2 s).
What is *not* cheap is keeping 14 MB of traces per run, so each run is reduced
here to the numbers the comparisons actually need.

Variants
--------
base        the default configuration
seed        different initialisation, dataset and sample order
lr          different learning rate (update scale)
init        xavier_uniform instead of he_normal
labels      labels shuffled across the training inputs (task destroyed, data kept)
unit_perm   hidden units relabelled -- an exact symmetry of the architecture, so
            the reduced features must reproduce ``base`` up to numerical noise

What the last control can and cannot show: the partition itself is
label-free, so it is permutation-equivariant by construction; what is tested
here is that ``r_eff``, the cluster-size multiset and the coherence statistics
are invariant.  A cluster that survives only for one *numbering* of the hidden
units would show up as a disagreement in those numbers.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from analysis import circular, observables, spectral
from config import Config
from train import run_training

CLUSTER_THRESHOLD = 0.9
MASK_TAU = 1e-3


def default_specs(n_seeds: int = 4) -> list[dict[str, object]]:
    """The control set: one base run plus the variants of the brief."""
    specs: list[dict[str, object]] = [{"kind": "base", "value": "default"}]
    specs += [
        {"kind": "seed", "value": str(s), "overrides": {"seed": s}}
        for s in (0, 1, 7, 123)[:n_seeds]
    ]
    specs += [
        {"kind": "lr", "value": v, "overrides": {"learning_rate": float(v)}}
        for v in ("0.003", "0.03")
    ]
    specs += [{"kind": "init", "value": "xavier_uniform", "overrides": {"init": "xavier_uniform"}}]
    specs += [
        {"kind": "labels", "value": f"shuffle{s}", "label_seed": s} for s in (0, 1)
    ]
    specs += [{"kind": "unit_perm", "value": "cyclic", "permute_units": [1, 2, 3, 4, 5, 0]}]
    return specs


def _layer_codes(groups: list[str]) -> np.ndarray:
    return np.unique(np.asarray(groups), return_inverse=True)[1]


def summarise(labels: list[str], groups: list[str], mat: np.ndarray) -> dict[str, object]:
    """Coherence, partition, entropies and rank for one observation layer."""
    F, k = observables.spectrum(mat)
    sim = circular.phase_coherence(F, k, tau=MASK_TAU)
    order = circular.phase_order(sim)
    partition = circular.cluster_partition(sim, CLUSTER_THRESHOLD)
    sizes = np.bincount(partition)[1:]
    codes = _layer_codes(groups)
    return {
        "labels": labels,
        "r_eff": spectral.singular_report(F)["r_eff"],
        "n_clusters": int(sizes.size),
        "largest_share": float(sizes.max() / sizes.sum()) if sizes.size else 0.0,
        "adjacent_coherence": circular.adjacent_coherence(sim, order),
        "ari_layers": circular.adjusted_rand(partition, codes),
        "nmi_layers": circular.normalized_mutual_info(partition, codes),
        "spectral_entropy_median": float(np.median(spectral.spectral_entropy(F, k))),
        "phase_entropy_median": float(np.median(spectral.phase_entropy(F, k, MASK_TAU))),
        "partition": partition,
        "order": order,
    }


def features_for(cfg: Config, spec: dict[str, object]) -> dict[str, object]:
    """Train one variant and reduce its traces to comparable numbers."""
    overrides = dict(spec.get("overrides") or {})
    run_cfg = replace(cfg, **overrides) if overrides else cfg
    result = run_training(
        run_cfg,
        observe=True,
        label_seed=spec.get("label_seed"),  # type: ignore[arg-type]
        permute_units=spec.get("permute_units"),  # type: ignore[arg-type]
    )
    traces = result["traces"]
    assert traces is not None

    mech_labels, mech_groups, mech_mat = observables.channel_matrix(traces)
    func_labels, func_groups, func_mat = observables.functional_matrix(traces)
    mech = summarise(mech_labels, mech_groups, mech_mat)
    func = summarise(func_labels, func_groups, func_mat)

    summary = result["summary"]
    return {
        "kind": spec["kind"],
        "value": spec["value"],
        "r_eff": mech["r_eff"],
        "r_eff_functional": func["r_eff"],
        "n_clusters": mech["n_clusters"],
        "n_clusters_functional": func["n_clusters"],
        "largest_share": mech["largest_share"],
        "adjacent_coherence": mech["adjacent_coherence"],
        "adjacent_coherence_functional": func["adjacent_coherence"],
        "ari_layers": mech["ari_layers"],
        "nmi_layers": mech["nmi_layers"],
        "spectral_entropy_median": mech["spectral_entropy_median"],
        "phase_entropy_median": mech["phase_entropy_median"],
        "final_loss": summary["final_loss"],
        "test_accuracy": summary["test_accuracy"],
        "partition": mech["partition"],
        "partition_functional": func["partition"],
        "cluster_sizes": sorted(np.bincount(mech["partition"])[1:].tolist(), reverse=True),
    }


def build(cfg: Config, specs: list[dict[str, object]]) -> list[dict[str, object]]:
    """Run every spec and return the feature records in order."""
    return [features_for(cfg, spec) for spec in specs]
