"""Batch A: five cheap analyses over one recorded run, plus controls.

  1. control ensemble   seed / lr / init / shuffled labels / unit permutation
  2. detrend + FFT and difference + FFT -- additional views, raw is kept
  3. log power spectrum, spectral entropy, phase entropy
  4. complex SVD, effective rank, effective rank over time
  5. circular statistics and masked phase-coherence clustering

Everything is computed twice: on the mechanistic layer (104 recorded channels:
weights, biases, gradients, node states, loss) and on the functional layer (the
8 probe margins ``p(red) - p(blue)``), because "what the network computes" and
"how it stores it" need not have the same structure.

Usage
-----
    python analyze.py                        # runs/default, with the controls
    python analyze.py --run runs/x --no-ensemble
    python analyze.py --taus 0,1e-3,1e-2,1e-1

Outputs, under ``<run>/analysis/``: ``summary.json``, ``matrices.npz`` and the
SVG figures ``log_power_*.svg``, ``entropy.svg``, ``svd.svg``,
``eff_rank_time.svg``, ``coherence.svg``, ``ensemble.svg``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import visualize
from analysis import circular, ensemble, observables, spectral
from config import Config

import matplotlib.pyplot as plt  # noqa: E402  (after visualize sets the backend)

FIGURE_SUFFIX = visualize.FIGURE_SUFFIX
CLUSTER_THRESHOLD = 0.9
FAMILY = {
    "W1": "param", "b1": "param", "W2": "param", "b2": "param",
    "dW1": "grad", "db1": "grad", "dW2": "grad", "db2": "grad",
}
FAMILY_COLOUR = {"param": "#1f77b4", "grad": "#d62728", "node": "#2ca02c", "probe": "#9467bd"}


def load_traces(run_dir: Path) -> dict[str, np.ndarray]:
    with np.load(run_dir / "traces.npz") as handle:
        return {name: handle[name] for name in handle.files}


def family_of(group: str) -> str:
    return FAMILY.get(group, "probe" if group == "probe" else "node")


def analyse_layer(
    labels: list[str], groups: list[str], mat: np.ndarray, tau: float
) -> dict[str, dict[str, object]]:
    """Per view: spectrum, coherence, order, partition, entropies, SVD."""
    out: dict[str, dict[str, object]] = {}
    for view in observables.VIEWS:
        F, k = observables.spectrum(observables.apply_view(mat, view))
        sim = circular.phase_coherence(F, k, tau)
        out[view] = {
            "F": F,
            "k": k,
            "coherence": sim,
            "order": circular.phase_order(sim),
            "partition": circular.cluster_partition(sim, CLUSTER_THRESHOLD),
            "spectral_entropy": spectral.spectral_entropy(F, k, tau),
            "phase_entropy": spectral.phase_entropy(F, k, tau),
            "concentration": circular.mean_resultant(F, k, tau),
            "singular": spectral.singular_report(F),
        }
    return out


def mask_sweep(
    groups: list[str], mat: np.ndarray, taus: tuple[float, ...]
) -> list[dict[str, float]]:
    """How the partition reacts to dropping weak bins; tau=0 is the reference."""
    F, k = observables.spectrum(mat)
    codes = np.unique(np.asarray(groups), return_inverse=True)[1]
    rows: list[dict[str, float]] = []
    reference = None
    for tau in taus:
        sim = circular.phase_coherence(F, k, tau)
        order = circular.phase_order(sim)
        partition = circular.cluster_partition(sim, CLUSTER_THRESHOLD)
        reference = partition if reference is None else reference
        sizes = np.bincount(partition)[1:]
        rows.append(
            {
                "tau": float(tau),
                "bins_kept": int(circular.bin_mask(F, k, tau).sum()),
                "n_clusters": int(sizes.size),
                "largest_share": float(sizes.max() / sizes.sum()) if sizes.size else 0.0,
                "adjacent_coherence": circular.adjacent_coherence(sim, order),
                "ari_vs_tau0": circular.adjusted_rand(partition, reference),
                "ari_layers": circular.adjusted_rand(partition, codes),
                "mean_concentration": float(np.mean(circular.mean_resultant(F, k, tau))),
            }
        )
    return rows


def layer_summary(
    labels: list[str],
    groups: list[str],
    analysis: dict[str, dict[str, object]],
) -> dict[str, dict[str, object]]:
    codes = np.unique(np.asarray(groups), return_inverse=True)[1]
    out: dict[str, dict[str, object]] = {}
    for view, data in analysis.items():
        partition = np.asarray(data["partition"])
        sizes = np.bincount(partition)[1:]
        singular = np.asarray(data["singular"]["singular"])  # type: ignore[index]
        out[view] = {
            "r_eff": float(data["singular"]["r_eff"]),  # type: ignore[index]
            "n_clusters": int(sizes.size),
            "largest_share": float(sizes.max() / sizes.sum()) if sizes.size else 0.0,
            "adjacent_coherence": circular.adjacent_coherence(
                np.asarray(data["coherence"]), np.asarray(data["order"])
            ),
            "ari_layers": circular.adjusted_rand(partition, codes),
            "nmi_layers": circular.normalized_mutual_info(partition, codes),
            "spectral_entropy_median": float(np.median(data["spectral_entropy"])),  # type: ignore[arg-type]
            "phase_entropy_median": float(np.median(data["phase_entropy"])),  # type: ignore[arg-type]
            "concentration_median": float(np.median(data["concentration"])),  # type: ignore[arg-type]
            "top_singular": [float(v) for v in singular[:5]],
            "cluster_sizes": sorted(sizes.tolist(), reverse=True),
        }
    return out


# ---------------------------------------------------------------- figures
def _log_power_grid(
    analysis: dict[str, dict[str, object]],
    title: str,
    path: Path,
    columns: int = 2,
) -> Path:
    views = list(analysis)
    rows = int(np.ceil(len(views) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(13.0, 3.1 * rows + 0.6), squeeze=False)
    for ax, view in zip(axes.ravel(), views):
        data = analysis[view]
        power = np.abs(np.asarray(data["F"])) ** 2
        order = np.asarray(data["order"])
        db = 10.0 * np.log10(np.maximum(power[order], 1e-300))
        lo, hi = np.percentile(db, [1.0, 99.9])
        im = ax.imshow(
            db, aspect="auto", interpolation="none", cmap="magma",
            vmin=lo, vmax=max(hi, lo + 1e-9),
        )
        ax.set_title(
            f"{view}   r_eff = {data['singular']['r_eff']:.2f}", fontsize=9  # type: ignore[index]
        )
        ax.set_yticks([])
        ax.set_xlabel("frequency index k", fontsize=7)
        ax.tick_params(labelsize=6)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01).ax.tick_params(labelsize=6)
    for ax in axes.ravel()[len(views):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return visualize.save_figure(fig, path, dpi=130)


def _entropy_figure(
    labels: list[str],
    groups: list[str],
    analysis: dict[str, dict[str, object]],
    title: str,
    path: Path,
) -> Path:
    views = list(analysis)
    spectral_med = [float(np.median(analysis[v]["spectral_entropy"])) for v in views]  # type: ignore[arg-type]
    phase_med = [float(np.median(analysis[v]["phase_entropy"])) for v in views]  # type: ignore[arg-type]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.8))
    x = np.arange(len(views))
    axes[0].bar(x - 0.2, spectral_med, width=0.4, label="spectral entropy", color="#1f77b4")
    axes[0].bar(x + 0.2, phase_med, width=0.4, label="phase entropy", color="#ff7f0e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(views, fontsize=8)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("median over channels (0..1)", fontsize=8)
    axes[0].set_title("entropy per view", fontsize=9)
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.25, linewidth=0.5)

    raw = analysis["raw"]
    colours = [FAMILY_COLOUR[family_of(g)] for g in groups]
    axes[1].scatter(
        np.asarray(raw["spectral_entropy"]), np.asarray(raw["phase_entropy"]),  # type: ignore[arg-type]
        c=colours, s=14, linewidths=0,
    )
    for name, colour in FAMILY_COLOUR.items():
        if name in set(family_of(g) for g in groups):
            axes[1].scatter([], [], c=colour, s=14, label=name)
    axes[1].set_xlabel("spectral entropy (raw view)", fontsize=8)
    axes[1].set_ylabel("phase entropy (raw view)", fontsize=8)
    axes[1].set_title("per channel, raw view", fontsize=9)
    axes[1].legend(fontsize=7)
    axes[1].grid(True, alpha=0.25, linewidth=0.5)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return visualize.save_figure(fig, path, dpi=130)


def _svd_figure(
    mech: dict[str, dict[str, object]],
    func: dict[str, dict[str, object]],
    title: str,
    path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.8))
    for view, data in mech.items():
        singular = np.asarray(data["singular"]["singular"])  # type: ignore[index]
        axes[0].semilogy(np.arange(1, singular.size + 1), singular, linewidth=1.0, label=f"mech {view}")
    for view, data in func.items():
        singular = np.asarray(data["singular"]["singular"])  # type: ignore[index]
        axes[0].semilogy(
            np.arange(1, singular.size + 1), singular, linewidth=0.9, linestyle="--",
            label=f"func {view}",
        )
    axes[0].set_xlabel("mode index i", fontsize=8)
    axes[0].set_ylabel(r"$\sigma_i$", fontsize=8)
    axes[0].set_title("singular value decay (solid = mechanistic, dashed = functional)", fontsize=9)
    axes[0].legend(fontsize=6, ncol=2)
    axes[0].grid(True, alpha=0.25, linewidth=0.5)

    views = list(mech)
    x = np.arange(len(views))
    axes[1].bar(x - 0.2, [mech[v]["singular"]["r_eff"] for v in views], width=0.4, label="mechanistic")  # type: ignore[index]
    axes[1].bar(x + 0.2, [func[v]["singular"]["r_eff"] for v in views], width=0.4, label="functional")  # type: ignore[index]
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(views, fontsize=8)
    axes[1].set_ylabel("effective rank", fontsize=8)
    axes[1].set_title("effective rank per view", fontsize=9)
    axes[1].legend(fontsize=7)
    axes[1].grid(True, alpha=0.25, linewidth=0.5)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return visualize.save_figure(fig, path, dpi=130)


def _rank_time_figure(
    curves: dict[str, dict[str, np.ndarray]], title: str, path: Path, window: int, hop: int
) -> Path:
    fig, ax = plt.subplots(figsize=(11.0, 3.6))
    for layer, views in curves.items():
        for view, data in views.items():
            ax.plot(
                data["centers"], data["r_eff"],
                linewidth=1.1 if layer == "mechanistic" else 0.9,
                linestyle="-" if layer == "mechanistic" else "--",
                label=f"{layer[:4]} {view}",
            )
    ax.set_xlabel("training step", fontsize=8)
    ax.set_ylabel("effective rank (in window)", fontsize=8)
    ax.set_title(f"{title}    window={window}, hop={hop}", fontsize=10)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(fontsize=6, ncol=4)
    fig.tight_layout()
    return visualize.save_figure(fig, path, dpi=130)


def _coherence_figure(
    names: list[str],
    views: list[dict[str, object]],
    rows_summary: list[dict[str, object]],
    title: str,
    path: Path,
) -> Path:
    columns = 2
    rows = int(np.ceil(len(names) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12.0, 5.2 * rows), squeeze=False)
    for ax, name, data, info in zip(axes.ravel(), names, views, rows_summary):
        order = np.asarray(data["order"])
        sim = np.asarray(data["coherence"])[np.ix_(order, order)]
        part = np.asarray(data["partition"])[order]
        im = ax.imshow(sim, cmap="RdBu_r", vmin=-1.0, vmax=1.0, interpolation="none")
        for row in range(1, part.size):
            if part[row] != part[row - 1]:
                ax.axhline(row - 0.5, color="black", linewidth=0.7, alpha=0.7)
                ax.axvline(row - 0.5, color="black", linewidth=0.7, alpha=0.7)
        ax.set_title(
            f"{name}   clusters={info['n_clusters']}, ARI(layers)={info['ari_layers']:.2f}",
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return visualize.save_figure(fig, path, dpi=130)


def _mask_sweep_figure(
    sweeps: dict[str, list[dict[str, float]]], title: str, path: Path
) -> Path:
    """The mask sweep as a figure: bins kept, cluster count and ARI against tau."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    colours = {"mechanistic": "#1f77b4", "functional": "#9467bd"}
    labels = [f"{row['tau']:g}" for row in sweeps["mechanistic"]]
    x = np.arange(len(labels))
    for layer, rows in sweeps.items():
        bins = [row["bins_kept"] for row in rows]
        clusters = [row["n_clusters"] for row in rows]
        axes[0].semilogy(x, bins, marker="o", color=colours[layer], label=layer)
        axes[1].plot(x, clusters, marker="o", color=colours[layer], label=layer)
        for xi, value in zip(x, clusters):
            axes[1].annotate(str(int(value)), (xi, value), textcoords="offset points",
                             xytext=(0, 5), ha="center", fontsize=6)
        axes[2].plot(x, [row["ari_vs_tau0"] for row in rows], marker="o",
                     color=colours[layer], label=f"{layer}: vs tau=0")
        axes[2].plot(x, [row["ari_layers"] for row in rows], marker="s", linestyle="--",
                     color=colours[layer], label=f"{layer}: vs layers")
    for ax, caption in zip(
        axes,
        ("bins kept", f"clusters at coherence {CLUSTER_THRESHOLD}", "adjusted Rand index"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("mask threshold tau (fraction of strongest non-DC bin)", fontsize=7)
        ax.set_title(caption, fontsize=9)
        ax.grid(True, alpha=0.25, linewidth=0.5)
    axes[1].set_ylim(0.0, max(1.15 * max(r["n_clusters"] for r in rows)
                              for rows in sweeps.values()))
    axes[2].set_ylim(-0.05, 1.05)
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    axes[2].legend(fontsize=6)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return visualize.save_figure(fig, path, dpi=130)


def _ensemble_figure(records: list[dict[str, object]], title: str, path: Path) -> Path:
    kinds = sorted({str(r["kind"]) for r in records})
    palette = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.8))
    for index, kind in enumerate(kinds):
        rows = [r for r in records if r["kind"] == kind]
        axes[0].scatter(
            [float(r["r_eff"]) for r in rows],
            [float(r["n_clusters"]) for r in rows],
            s=32, color=palette(index % 10), label=kind,
        )
        axes[1].bar(
            [index + 0.5 * (i - (len(rows) - 1) / 2) for i in range(len(rows))],
            [float(r["ari_layers"]) for r in rows],
            width=0.35, color=palette(index % 10), label=kind,
        )
    axes[0].set_xlabel("effective rank (raw view)", fontsize=8)
    axes[0].set_ylabel(f"clusters at coherence {CLUSTER_THRESHOLD}", fontsize=8)
    axes[0].set_title("low-rankness vs cluster count", fontsize=9)
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.25, linewidth=0.5)
    axes[1].set_ylabel("ARI(partition, layer)", fontsize=8)
    axes[1].set_xticks(np.arange(len(kinds)) + 0.5)
    axes[1].set_xticklabels(kinds, fontsize=7)
    axes[1].set_title("agreement with the true layer grouping", fontsize=9)
    axes[1].grid(True, alpha=0.25, linewidth=0.5, axis="y")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return visualize.save_figure(fig, path, dpi=130)


# ---------------------------------------------------------------- driver
def run(run_dir: Path, with_ensemble: bool, n_seeds: int, taus: tuple[float, ...],
        window: int, hop: int) -> dict[str, object]:
    out_dir = run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    traces = load_traces(run_dir)

    mech_labels, mech_groups, mech_mat = observables.channel_matrix(traces)
    func_labels, func_groups, func_mat = observables.functional_matrix(traces)
    print(f"mechanistic: {mech_mat.shape[0]} steps x {mech_mat.shape[1]} channels")
    print(f"functional : {func_mat.shape[0]} steps x {func_mat.shape[1]} probes")

    tau = 1e-3
    mech = analyse_layer(mech_labels, mech_groups, mech_mat, tau)
    func = analyse_layer(func_labels, func_groups, func_mat, tau)
    mech_sum = layer_summary(mech_labels, mech_groups, mech)
    func_sum = layer_summary(func_labels, func_groups, func)

    curves: dict[str, dict[str, np.ndarray]] = {}
    windows: dict[str, tuple[int, int]] = {}
    for layer, mat in (("mechanistic", mech_mat), ("functional", func_mat)):
        # Short runs must not fail: clamp the window to the shortest view (diff1
        # loses one row) and keep the actual values in the summary.
        steps = mat.shape[0] - 1
        layer_window = min(window, steps)
        layer_hop = max(1, min(hop, layer_window))
        windows[layer] = (layer_window, layer_hop)
        curves[layer] = {}
        if layer_window < 8:
            print(f"{layer}: r_eff(t) skipped, {steps} steps are too few")
            continue
        for view in observables.VIEWS:
            centers, ranks = spectral.effective_rank_over_time(
                observables.apply_view(mat, view), window=layer_window, hop=layer_hop
            )
            curves[layer][view] = {"centers": centers, "r_eff": ranks}

    sweep_mech = mask_sweep(mech_groups, mech_mat, taus)
    sweep_func = mask_sweep(func_groups, func_mat, taus)

    summary: dict[str, object] = {
        "run": str(run_dir),
        "tau": tau,
        "cluster_threshold": CLUSTER_THRESHOLD,
        "steps": int(mech_mat.shape[0]),
        "channels": int(mech_mat.shape[1]),
        "probes": int(func_mat.shape[1]),
        "mechanistic": mech_sum,
        "functional": func_sum,
        "mask_sweep": {"mechanistic": sweep_mech, "functional": sweep_func},
        "eff_rank_time": {
            layer: {view: {"window": windows[layer][0], "hop": windows[layer][1],
                           "centers": d["centers"].tolist(),
                           "r_eff": d["r_eff"].tolist()}
                    for view, d in views.items()}
            for layer, views in curves.items()
        },
    }

    figures = [
        _log_power_grid(mech, "mechanistic layer: 10*log10 power per view (rows sorted by phase)",
                        out_dir / f"log_power_mechanistic{FIGURE_SUFFIX}"),
        _log_power_grid(func, "functional layer (probe margins): 10*log10 power per view",
                        out_dir / f"log_power_functional{FIGURE_SUFFIX}", columns=4),
        _entropy_figure(mech_labels, mech_groups, mech, "spectral and phase entropy (mechanistic)",
                        out_dir / f"entropy{FIGURE_SUFFIX}"),
        _svd_figure(mech, func, "complex SVD of the spectrum", out_dir / f"svd{FIGURE_SUFFIX}"),
        _coherence_figure(
            [f"mech {view}" for view in ("raw", "diff1")]
            + [f"func {view}" for view in ("raw", "diff1")],
            [mech["raw"], mech["diff1"], func["raw"], func["diff1"]],
            [mech_sum["raw"], mech_sum["diff1"], func_sum["raw"], func_sum["diff1"]],
            "phase coherence, rows sorted by the same clustering",
            out_dir / f"coherence{FIGURE_SUFFIX}",
        ),
        _mask_sweep_figure(
            {"mechanistic": sweep_mech, "functional": sweep_func},
            "amplitude masking of weak bins",
            out_dir / f"mask_sweep{FIGURE_SUFFIX}",
        ),
    ]
    if curves["mechanistic"]:
        figures.append(
            _rank_time_figure(
                curves, "effective rank over time",
                out_dir / f"eff_rank_time{FIGURE_SUFFIX}",
                windows["mechanistic"][0], windows["mechanistic"][1],
            )
        )

    ensemble_rows: list[dict[str, object]] = []
    if with_ensemble:
        cfg = Config.from_json(str(run_dir / "config.json"))
        specs = ensemble.default_specs(n_seeds)
        print(f"ensemble  : {len(specs)} control runs")
        ensemble_rows = ensemble.build(cfg, specs)
        figures.append(
            _ensemble_figure(ensemble_rows, "control ensemble", out_dir / f"ensemble{FIGURE_SUFFIX}")
        )
        summary["ensemble"] = [
            {k: v for k, v in row.items() if not isinstance(v, np.ndarray)} for row in ensemble_rows
        ]

    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    arrays: dict[str, np.ndarray] = {
        "mechanistic_labels": np.array(mech_labels),
        "functional_labels": np.array(func_labels),
    }
    for layer, data in (("mechanistic", mech), ("functional", func)):
        for view, item in data.items():
            prefix = f"{layer}_{view}"
            arrays[f"{prefix}_coherence"] = np.asarray(item["coherence"], dtype=np.float32)
            arrays[f"{prefix}_partition"] = np.asarray(item["partition"], dtype=np.int32)
            arrays[f"{prefix}_order"] = np.asarray(item["order"], dtype=np.int32)
            arrays[f"{prefix}_spectral_entropy"] = np.asarray(item["spectral_entropy"])
            arrays[f"{prefix}_phase_entropy"] = np.asarray(item["phase_entropy"])
            arrays[f"{prefix}_singular"] = np.asarray(item["singular"]["singular"])  # type: ignore[index]
        for view, curve in curves[layer].items():
            arrays[f"{layer}_{view}_rank_centers"] = curve["centers"]
            arrays[f"{layer}_{view}_rank_time"] = curve["r_eff"]
    if ensemble_rows:
        arrays["ensemble_partition"] = np.stack([r["partition"] for r in ensemble_rows])  # type: ignore[arg-type]
        arrays["ensemble_r_eff"] = np.array([r["r_eff"] for r in ensemble_rows], dtype=np.float64)
        arrays["ensemble_kind"] = np.array([str(r["kind"]) for r in ensemble_rows])
    np.savez_compressed(out_dir / "matrices.npz", **arrays)
    return {"summary": summary, "figures": figures, "arrays": arrays}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batch A analyses over one recorded run")
    parser.add_argument("--run", type=Path, default=Path("runs/default"))
    parser.add_argument("--no-ensemble", dest="ensemble", action="store_false", default=True)
    parser.add_argument("--ensemble-seeds", type=int, default=4)
    parser.add_argument("--taus", type=str, default="0,1e-3,1e-2,1e-1")
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--hop", type=int, default=256)
    args = parser.parse_args(argv)

    taus = tuple(float(part) for part in args.taus.split(",") if part.strip())
    result = run(args.run, args.ensemble, args.ensemble_seeds, taus, args.window, args.hop)
    summary = result["summary"]
    assert isinstance(summary, dict)
    mech = summary["mechanistic"]
    assert isinstance(mech, dict)
    for view, row in mech.items():
        print(
            f"{view:8s} r_eff={row['r_eff']:5.2f}  clusters={row['n_clusters']:2d}  "
            f"adj={row['adjacent_coherence']:.3f}  ARI(layers)={row['ari_layers']:+.2f}"
        )
    print(f"figures    : {len(result['figures'])} file(s) under {args.run / 'analysis'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
