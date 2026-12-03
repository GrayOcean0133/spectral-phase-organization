"""Figures A-J: per-channel time/frequency panels and whole-network heatmaps.

Every plot is drawn from the recorded arrays without interpolation
(``interpolation="none"`` for heatmaps), so no texture is invented between
samples.  Real and imaginary heatmaps share one symmetric colour range.

STFT figures, when enabled, go to their own ``stft/`` directory with explicit
"STFT" titles so they can never be mistaken for the full-sequence FFT.

Every figure is written as SVG.  Only the two genuinely dense objects are
embedded as lossless rasters -- the heatmap cell grid (one pixel per sample, as
with ``interpolation="none"``) and the 10^4-point complex-plane scatter of
panel F -- so axis text, ticks, labels and every plotted curve and line stay
vector: they zoom and typeset without pixel steps, while the 10^6 heatmap cells
and 10^4 markers do not become 10^6 SVG shapes.

Heatmap rows are ordered by ``arg F(k)`` similarity, computed as the
amplitude-weighted phase coherence of ``analysis.circular.phase_coherence`` and turned into
an ordering by average-linkage clustering with optimal leaf ordering.  The same
row order is used by G, H, I and J so the four figures stay comparable row by
row.  Only the row order changes: every cell value is the untouched spectrum.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Fixed SVG id salt: identical traces then give byte-identical SVG files.
matplotlib.rcParams["svg.hashsalt"] = "nblh"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import fourier  # noqa: E402
from analysis.circular import phase_coherence, phase_order  # noqa: E402
from analysis.observables import (  # noqa: E402
    all_channels,
    channel_matrix as _channel_matrix,
)
from config import Config  # noqa: E402

# Single output format for every figure.  Dense objects (heatmap cell grid,
# complex-plane scatter) stay embedded rasters; text, ticks and curves are vector.
FIGURE_SUFFIX = ".svg"


def _safe(label: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.\-]+", "_", label).strip("_")


def save_figure(fig, path: Path, dpi: int) -> Path:
    """Save and close, dropping the timestamp so reruns are byte-identical."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, metadata={"Date": None})
    plt.close(fig)
    return path


def _style(ax) -> None:
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.tick_params(labelsize=7)


def plot_channel_panel(label: str, series: np.ndarray, path: Path) -> Path:
    """A-F for one channel: time, Re F, Im F, |F|, arg F, complex scatter."""
    series = np.asarray(series, dtype=np.float64)
    T = series.size
    spectra = fourier.fft_full(series)
    shifted = fourier.shift(spectra)
    k = fourier.frequency_index(T)

    fig, ax = plt.subplots(2, 3, figsize=(12.0, 6.4))
    ax[0, 0].plot(np.arange(T), series, linewidth=0.7, color="tab:blue")
    ax[0, 0].set_title("A. time domain  s(t)", fontsize=9)
    ax[0, 0].set_xlabel("training step t")

    ax[0, 1].plot(k, shifted.real, linewidth=0.7, color="tab:red")
    ax[0, 1].set_title("B. Re F(k)", fontsize=9)

    ax[0, 2].plot(k, shifted.imag, linewidth=0.7, color="tab:green")
    ax[0, 2].set_title("C. Im F(k)", fontsize=9)

    ax[1, 0].plot(k, np.abs(shifted), linewidth=0.7, color="tab:purple")
    ax[1, 0].set_title("D. |F(k)|", fontsize=9)

    ax[1, 1].plot(k, np.angle(shifted), linewidth=0.5, color="tab:orange")
    ax[1, 1].set_title("E. arg F(k)", fontsize=9)
    ax[1, 1].set_ylim(-np.pi, np.pi)

    ax[1, 2].scatter(
        shifted.real, shifted.imag, c=k, cmap="twilight", s=4, linewidths=0,
        rasterized=True,  # 10^4 markers would otherwise be 10^4 SVG shapes
    )
    ax[1, 2].set_title("F. complex plane (colour = k)", fontsize=9)
    ax[1, 2].set_xlabel("Re F")
    ax[1, 2].set_ylabel("Im F")

    for a in ax.ravel():
        _style(a)
    fig.suptitle(f"{label}    T = {T}", fontsize=10)
    fig.tight_layout()
    # dpi only sets the resolution of the rasterised panel-F scatter; the rest
    # of the file is vector and unaffected.
    return save_figure(fig, path, dpi=200)


def plot_channel_panels(traces: dict[str, np.ndarray], out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir) / "panels"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for label, series in all_channels(traces):
        paths.append(
            plot_channel_panel(label, series, out_dir / f"{_safe(label)}{FIGURE_SUFFIX}")
        )
    return paths


def _draw_heatmap(
    data: np.ndarray,
    labels: list[str],
    k: np.ndarray,
    title: str,
    path: Path,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Path:
    n_channels, T = data.shape
    height = max(5.0, 0.16 * n_channels)
    fig, ax = plt.subplots(figsize=(13.0, height))
    im = ax.imshow(
        data,
        aspect="auto",
        interpolation="none",
        origin="upper",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    ticks = np.linspace(0, T - 1, 9).round().astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(int(k[i])) for i in ticks], fontsize=7)
    ax.set_xlabel("frequency index k (full FFT, fftshift display order)", fontsize=8)
    ax.set_ylabel("parameter / node index (rows sorted by arg F(k) similarity)", fontsize=8)
    ax.set_yticks(np.arange(n_channels))
    ax.set_yticklabels(labels, fontsize=6)

    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    fig.tight_layout()
    return save_figure(fig, path, dpi=150)


def plot_heatmaps(traces: dict[str, np.ndarray], out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir) / "heatmaps"
    out_dir.mkdir(parents=True, exist_ok=True)

    labels, _, mat = _channel_matrix(traces)  # (T, C)
    spectra = fourier.fft_full(mat)  # full DFT along time (axis 0) -> (T, C)
    display = fourier.shift(spectra).T  # (C, T) display order
    T = display.shape[1]
    k = fourier.frequency_index(T)

    # One row order for all heatmaps, so G/H/I/J stay aligned row by row.
    order = phase_order(phase_coherence(display, k))
    display = display[order]
    labels = [labels[i] for i in order]

    sym = float(max(np.abs(display.real).max(), np.abs(display.imag).max()))
    amp = np.abs(display)
    phase = np.angle(display)

    paths = [
        _draw_heatmap(
            display.real, labels, k,
            "G. whole network: Re F(k)  (shared symmetric scale)",
            out_dir / f"heatmap_G_real{FIGURE_SUFFIX}", "RdBu_r", -sym, sym,
        ),
        _draw_heatmap(
            display.imag, labels, k,
            "H. whole network: Im F(k)  (same scale as G)",
            out_dir / f"heatmap_H_imag{FIGURE_SUFFIX}", "RdBu_r", -sym, sym,
        ),
        _draw_heatmap(
            amp, labels, k,
            "I. whole network: |F(k)|",
            out_dir / f"heatmap_I_amplitude{FIGURE_SUFFIX}", "viridis", 0.0, float(amp.max()),
        ),
        _draw_heatmap(
            phase, labels, k,
            "J. whole network: arg F(k)",
            out_dir / f"heatmap_J_phase{FIGURE_SUFFIX}", "twilight", -np.pi, np.pi,
        ),
    ]

    # Auxiliary pair: still one symmetric range shared by Re and Im, but taken
    # from the imaginary part so that its (much weaker) structure stays visible
    # next to the DC-dominated real part.  No scaling is applied to any series.
    sym_im = float(np.abs(display.imag).max())
    if sym_im > 0.0:
        paths += [
            _draw_heatmap(
                display.real, labels, k,
                "G-aux. whole network: Re F(k)  (shared scale = max|Im F|)",
                out_dir / f"heatmap_G_real_aux{FIGURE_SUFFIX}", "RdBu_r", -sym_im, sym_im,
            ),
            _draw_heatmap(
                display.imag, labels, k,
                "H-aux. whole network: Im F(k)  (same scale as G-aux)",
                out_dir / f"heatmap_H_imag_aux{FIGURE_SUFFIX}", "RdBu_r", -sym_im, sym_im,
            ),
        ]
    return paths


def plot_stft(traces: dict[str, np.ndarray], out_dir: Path, window: int, hop: int) -> list[Path]:
    """Optional STFT figures, kept separate from the full-FFT figures."""
    out_dir = Path(out_dir) / "stft"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    skipped = 0

    for label, series in all_channels(traces):
        series = np.asarray(series, dtype=np.float64)
        if series.size < window:
            skipped += 1
            continue
        spec, starts = fourier.stft(series, window, hop)
        spec = fourier.shift(spec)  # frequency on axis 0
        freq = fourier.frequency_index(window)

        sym = float(max(np.abs(spec.real).max(), np.abs(spec.imag).max()))
        x0, x1 = float(starts[0]), float(starts[-1])
        if len(starts) == 1:
            x0, x1 = x0 - 0.5, x0 + 0.5
        extent = (
            x0,
            x1,
            float(freq[0]) - 0.5,
            float(freq[-1]) + 0.5,
        )
        fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.6))
        panels = (
            (spec.real, "Re", "RdBu_r", -sym, sym),
            (spec.imag, "Im", "RdBu_r", -sym, sym),
            (np.abs(spec), "|.|", "viridis", 0.0, float(np.abs(spec).max())),
        )
        for ax, (data, name, cmap, vmin, vmax) in zip(axes, panels):
            im = ax.imshow(
                data,
                aspect="auto",
                interpolation="none",
                origin="lower",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                extent=extent,
            )
            ax.set_title(f"STFT {name}", fontsize=9)
            ax.set_xlabel("training step of frame start", fontsize=8)
            ax.set_ylabel("frequency index k", fontsize=8)
            if len(starts) == 1:
                ax.set_xticks([float(starts[0])])
            ax.tick_params(labelsize=7)
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
        fig.suptitle(
            f"STFT (not full FFT) of {label}    window={window}, hop={hop}", fontsize=10
        )
        fig.tight_layout()
        path = out_dir / f"stft_{_safe(label)}{FIGURE_SUFFIX}"
        paths.append(save_figure(fig, path, dpi=110))

    if skipped:
        print(f"STFT skipped for {skipped} channel(s) shorter than window={window}")
    return paths


def make_all(cfg: Config, traces: dict[str, np.ndarray] | None, out_dir: str | Path) -> list[Path]:
    if traces is None or cfg.viz == "none":
        return []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = plot_heatmaps(traces, out_dir)
    if cfg.viz == "all":
        paths += plot_channel_panels(traces, out_dir)
    if cfg.stft:
        paths += plot_stft(traces, out_dir, cfg.stft_window, cfg.stft_hop)
    return paths
