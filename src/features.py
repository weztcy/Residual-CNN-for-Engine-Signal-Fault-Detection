"""Numerical statistical and spectral feature extraction for baseline models."""

from __future__ import annotations

import numpy as np
from scipy import stats

FEATURE_NAMES: list[str] = [
    "mean",
    "std",
    "var",
    "min",
    "max",
    "median",
    "q25",
    "q75",
    "iqr",
    "ptp",
    "rms",
    "mean_abs",
    "abs_peak",
    "crest_factor",
    "skewness",
    "kurtosis",
    "energy",
    "zcr",
    "diff1_mean_abs",
    "diff1_std",
    "diff1_max_abs",
    "diff2_std",
    "autocorr_lag1",
    "autocorr_lag2",
    "autocorr_lag5",
    "local_max_ratio",
    "spec_total_power",
    "spec_max_mag",
    "spec_dom_norm_freq",
    "spec_centroid",
    "spec_spread",
    "spec_entropy",
    "spec_flatness",
    "spec_band_0_ratio",
    "spec_band_1_ratio",
    "spec_band_2_ratio",
    "spec_band_3_ratio",
    "spec_band_4_ratio",
]


def extract_numerical_features(X: np.ndarray) -> np.ndarray:
    """Compute statistical and numerical FFT spectral features for shape (N, 500).

    Note: Frequency axes are normalized sample-index bins in [0, 1] of Nyquist,
    since no physical sampling rate is specified in the FordA metadata.
    """
    if X.ndim == 1:
        X = X[None, :]
    X64 = np.asarray(X, dtype=np.float64)
    n_samples, length = X64.shape

    mean = X64.mean(axis=1)
    std = X64.std(axis=1)
    var = X64.var(axis=1)
    vmin = X64.min(axis=1)
    vmax = X64.max(axis=1)
    median = np.median(X64, axis=1)
    q25 = np.quantile(X64, 0.25, axis=1)
    q75 = np.quantile(X64, 0.75, axis=1)
    iqr = q75 - q25
    ptp = vmax - vmin
    energy = np.mean(X64 ** 2, axis=1)
    rms = np.sqrt(energy + 1e-12)
    mean_abs = np.mean(np.abs(X64), axis=1)
    abs_peak = np.max(np.abs(X64), axis=1)
    crest_factor = abs_peak / (rms + 1e-12)

    skewness = stats.skew(X64, axis=1, bias=False)
    kurtosis = stats.kurtosis(X64, axis=1, bias=False)
    skewness = np.nan_to_num(skewness, nan=0.0, posinf=0.0, neginf=0.0)
    kurtosis = np.nan_to_num(kurtosis, nan=0.0, posinf=0.0, neginf=0.0)

    centered = X64 - mean[:, None]
    signs = np.signbit(centered)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

    diff1 = np.diff(X64, axis=1)
    diff1_mean_abs = np.mean(np.abs(diff1), axis=1)
    diff1_std = np.std(diff1, axis=1)
    diff1_max_abs = np.max(np.abs(diff1), axis=1)
    diff2_std = np.std(np.diff(X64, n=2, axis=1), axis=1)

    denom = np.sum(centered ** 2, axis=1) + 1e-12
    ac1 = np.sum(centered[:, 1:] * centered[:, :-1], axis=1) / denom
    ac2 = np.sum(centered[:, 2:] * centered[:, :-2], axis=1) / denom
    ac5 = np.sum(centered[:, 5:] * centered[:, :-5], axis=1) / denom

    local_max = (X64[:, 1:-1] > X64[:, :-2]) & (X64[:, 1:-1] > X64[:, 2:])
    local_max_ratio = np.sum(local_max, axis=1) / float(length - 2)

    # Numerical rFFT on centered sequence (exclude DC bin 0 for shape-focused spectrum)
    fft_vals = np.fft.rfft(centered, axis=1)[:, 1:]
    mags = np.abs(fft_vals)
    power = mags ** 2
    n_bins = power.shape[1]
    norm_freqs = np.linspace(1.0 / n_bins, 1.0, n_bins)[None, :]

    total_power = np.sum(power, axis=1) + 1e-12
    spec_max_mag = np.max(mags, axis=1)
    dom_idx = np.argmax(power, axis=1)
    spec_dom_norm_freq = (dom_idx + 1) / float(n_bins)

    prob_spec = power / total_power[:, None]
    spec_centroid = np.sum(norm_freqs * prob_spec, axis=1)
    spec_spread = np.sqrt(np.sum(((norm_freqs - spec_centroid[:, None]) ** 2) * prob_spec, axis=1) + 1e-12)
    spec_entropy = -np.sum(prob_spec * np.log(prob_spec + 1e-12), axis=1) / np.log(float(n_bins))

    geom_mean = np.exp(np.mean(np.log(power + 1e-12), axis=1))
    arith_mean = np.mean(power + 1e-12, axis=1)
    spec_flatness = geom_mean / (arith_mean + 1e-12)

    # 5 equal normalized frequency bands
    band_edges = np.linspace(0, n_bins, 6, dtype=int)
    band_ratios = []
    for b in range(5):
        s_idx, e_idx = band_edges[b], band_edges[b + 1]
        band_ratios.append(np.sum(power[:, s_idx:e_idx], axis=1) / total_power)

    feats = np.column_stack(
        [
            mean,
            std,
            var,
            vmin,
            vmax,
            median,
            q25,
            q75,
            iqr,
            ptp,
            rms,
            mean_abs,
            abs_peak,
            crest_factor,
            skewness,
            kurtosis,
            energy,
            zcr,
            diff1_mean_abs,
            diff1_std,
            diff1_max_abs,
            diff2_std,
            ac1,
            ac2,
            ac5,
            local_max_ratio,
            total_power,
            spec_max_mag,
            spec_dom_norm_freq,
            spec_centroid,
            spec_spread,
            spec_entropy,
            spec_flatness,
            *band_ratios,
        ]
    )
    return feats.astype(np.float32)
