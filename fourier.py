"""Complex-frequency observation window.

This module is *not* part of the network: it takes an already recorded real
time series ``s(t)``, ``t = 0 .. T-1``, and applies the complete DFT

    F(k) = sum_t s(t) * exp(-2*pi*i*k*t/T),      k = 0 .. T-1

via ``numpy.fft.fft(data, axis=0)`` with ``complex128`` output.  ``rfft`` is
never used, so both positive and negative frequencies (the explicit conjugate
half) are retained.

No smoothing, filtering, detrending, downsampling or any other preprocessing
is applied to the time series.  ``fftshift`` is only used to reorder the
already computed spectrum for display; the stored spectrum is unshifted.

``stft`` is a separate, optional observation (windowed frames); it is never
confused with the full-sequence FFT.
"""

from __future__ import annotations

import numpy as np


def fft_full(series: np.ndarray) -> np.ndarray:
    """Complete DFT along the time axis (axis 0) as complex128."""
    data = np.asarray(series, dtype=np.float64)
    if data.size == 0:
        raise ValueError("series must not be empty")
    if data.shape[0] < 1:
        raise ValueError("series must have at least one time sample")
    return np.asarray(np.fft.fft(data, axis=0), dtype=np.complex128)


def shift(F: np.ndarray) -> np.ndarray:
    """Display-only reordering so the frequency axis runs -T/2 .. T/2-1."""
    return np.fft.fftshift(F, axes=0)


def frequency_index(T: int) -> np.ndarray:
    """Integer frequency indices k matching :func:`shift` output."""
    if T < 1:
        raise ValueError("T must be >= 1")
    return np.arange(-(T // 2), T - T // 2, dtype=np.int64)


def real_part(F: np.ndarray) -> np.ndarray:
    return np.real(F)


def imag_part(F: np.ndarray) -> np.ndarray:
    return np.imag(F)


def amplitude(F: np.ndarray) -> np.ndarray:
    return np.abs(F)


def phase(F: np.ndarray) -> np.ndarray:
    return np.angle(F)


def conjugate_symmetry_error(series: np.ndarray) -> float:
    """max |F[k] - conj(F[-k mod T])| for a real input series."""
    data = np.asarray(series, dtype=np.float64)
    if not np.all(np.isfinite(data)):
        raise ValueError("series contains non-finite values")
    F = np.fft.fft(data, axis=0)
    mirrored = np.conj(np.roll(F[::-1], 1, axis=0))
    return float(np.max(np.abs(F - mirrored)))


def ifft_roundtrip_error(series: np.ndarray) -> float:
    """max |ifft(fft(s)) - s|; must be ~1e-16 for a well-formed transform."""
    data = np.asarray(series, dtype=np.float64)
    restored = np.fft.ifft(np.fft.fft(data, axis=0), axis=0)
    return float(np.max(np.abs(restored.real - data)))


def stft(series: np.ndarray, window: int, hop: int) -> tuple[np.ndarray, np.ndarray]:
    """Hann-windowed short-time DFT of a real series.

    Returns ``(spectrum, starts)`` where ``spectrum`` has shape
    ``(window, n_frames)`` (frequency on axis 0, full complex FFT per frame)
    and ``starts`` holds the first time index of every frame.

    Windowing is part of the definition of the STFT itself and is therefore not
    a preprocessing step of the full FFT above.  Only complete frames are used;
    no padding, no resampling.
    """
    data = np.asarray(series, dtype=np.float64).ravel()
    if window < 4:
        raise ValueError("window must be >= 4")
    if hop < 1:
        raise ValueError("hop must be >= 1")
    if data.size < window:
        raise ValueError(f"series length {data.size} is shorter than window {window}")
    n_frames = 1 + (data.size - window) // hop
    starts = np.arange(n_frames, dtype=np.int64) * hop
    idx = starts[:, None] + np.arange(window, dtype=np.int64)[None, :]
    frames = data[idx] * np.hanning(window)[None, :]
    spectrum = np.asarray(np.fft.fft(frames, axis=1).T, dtype=np.complex128)
    return spectrum, starts
