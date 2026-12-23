# -*- coding: utf-8 -*-
"""Amplitude-robust PPG/ACC features for HR algorithm v1.2.

Signal processing choices:
- broad PPG band: 0.4--5 Hz for pulse morphology;
- HR PPG band: 0.55--3.5 Hz, then per-window median/MAD normalization;
- use independent PSD, autocorrelation, pulse-timing and ACC-referenced
  adaptive-cancellation views; the model learns when each view is reliable;
- never use Polar-derived QC tags as model features.
"""
from __future__ import annotations

import numpy as np
import scipy.signal
import scipy.stats

import scipy.signal

FS = 100.0


def bandpass_filter(x, fs=FS, low=0.5, high=8.0, order=3):
    """Zero-phase Butterworth band-pass (same definition as HR v1.2)."""
    x = np.asarray(x, dtype=np.float64)
    if not (0 < low < high < fs / 2):
        raise ValueError(f"Need 0 < low < high < fs/2; got {low=}, {high=}, {fs=}")
    sos = scipy.signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return scipy.signal.sosfiltfilt(sos, x, axis=-1)

EPS = 1e-9
HR_MIN = 40.0
HR_MAX = 190.0

FEATURE_NAMES = [
    "psd_hr_bpm", "psd_snr_db", "psd_peak_ratio", "psd_entropy",
    "psd_peak_width_bpm", "psd_second_peak_ratio", "psd_harmonic_ratio",
    "acf_hr_bpm", "acf_peak", "acf_prominence",
    "psd_acf_gap_bpm", "pulse_hr_bpm", "pulse_ibi_cv", "pulse_prominence",
    "anc_psd_hr_bpm", "anc_psd_snr_db", "anc_acf_hr_bpm", "anc_energy_ratio",
    "ppg_skew", "ppg_kurtosis", "ppg_zero_cross", "ppg_flat_fraction",
    "ppg_derivative_rms", "ppg_band_energy_ratio", "acc_rms", "acc_peak_hz",
    "acc_peak_ratio", "acc_entropy", "ppg_acc_coherence", "coherence_at_step",
    "hr_step_gap_bpm", "motion_flag",
]


def _safe(v: float, default: float = 0.0) -> float:
    return float(v) if np.isfinite(v) else float(default)


def _robust_normalize(x: np.ndarray) -> tuple[np.ndarray, float]:
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return x, 1.0
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-8:
        scale = float(np.std(x))
    if not np.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    return (x - med) / scale, scale


def prepare_signals(green: np.ndarray, acc: np.ndarray,
                    fs: float = FS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter continuous signals before slicing windows (avoids edge artifacts)."""
    green = np.asarray(green, dtype=np.float64)
    acc = np.asarray(acc, dtype=np.float64)
    ppg_morph = bandpass_filter(green, fs=fs, low=0.4, high=5.0, order=3)
    ppg_hr = bandpass_filter(green, fs=fs, low=0.55, high=3.5, order=3)
    acc_f = np.column_stack([
        bandpass_filter(acc[:, i], fs=fs, low=0.25, high=10.0, order=3)
        for i in range(3)
    ])
    return ppg_morph, ppg_hr, acc_f


def _nlms_cancel(target: np.ndarray, references: np.ndarray,
                 order: int = 6, mu: float = 0.025) -> np.ndarray:
    """Small per-window multi-axis NLMS, with normalized ACC references."""
    d = np.asarray(target, dtype=np.float64)
    r = np.asarray(references, dtype=np.float64)
    if r.ndim != 2 or r.shape[0] != len(d) or r.shape[1] != 3 or len(d) <= order:
        return d.copy()
    r = r / (np.std(r, axis=0, keepdims=True) + EPS)
    taps = r.shape[1] * order
    w = np.zeros(taps, dtype=np.float64)
    out = d.copy()
    for i in range(order, len(d)):
        x = r[i - order:i][::-1].reshape(-1)
        y = float(np.dot(w, x))
        e = d[i] - y
        w += mu * e * x / (float(np.dot(x, x)) + 1e-3)
        out[i] = e
    return out


def _periodogram(x: np.ndarray, fs: float, nfft: int = 4096):
    return scipy.signal.periodogram(
        np.asarray(x, dtype=np.float64), fs=fs, window="hann",
        nfft=nfft, detrend="constant", scaling="spectrum",
    )


def _interpolated_peak(freq: np.ndarray, power: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(power) - 1:
        return float(freq[idx])
    y = np.log(np.maximum(power[idx - 1:idx + 2], EPS))
    den = y[0] - 2.0 * y[1] + y[2]
    delta = 0.0 if abs(den) < EPS else 0.5 * (y[0] - y[2]) / den
    delta = float(np.clip(delta, -0.5, 0.5))
    return float(freq[idx] + delta * (freq[1] - freq[0]))


def _spectral_features(x: np.ndarray, fs: float) -> tuple[float, ...]:
    """HR-bounded PSD peak and scale-invariant spectral quality features."""
    f, p = _periodogram(x, fs)
    m = (f >= HR_MIN / 60.0) & (f <= HR_MAX / 60.0)
    if not m.any() or not np.isfinite(p[m]).any() or float(p[m].sum()) <= EPS:
        return (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    fm, pm = f[m], p[m]
    loc = scipy.signal.find_peaks(pm, distance=max(1, int(round(8.0 / (fm[1] - fm[0])))))[0]
    if not len(loc):
        loc = np.array([int(np.argmax(pm))])
    loc = loc[np.argsort(pm[loc])[::-1]]
    k = int(loc[0])
    peak_hz = _interpolated_peak(fm, pm, k)
    peak = float(pm[k])
    noise = float(np.median(pm)) + EPS
    snr_db = 10.0 * np.log10((peak + EPS) / noise)
    peak_ratio = peak / (float(pm.sum()) + EPS)
    pn = pm / (float(pm.sum()) + EPS)
    entropy = -float(np.sum(pn * np.log(pn + EPS))) / np.log(max(2, len(pn)))
    try:
        widths = scipy.signal.peak_widths(pm, [k], rel_height=0.5)[0]
        width_bpm = float(widths[0] * (fm[1] - fm[0]) * 60.0)
    except Exception:
        width_bpm = 0.0
    second_ratio = 0.0
    for j in loc[1:]:
        gap = abs(float(fm[j] - peak_hz)) * 60.0
        if gap >= 8.0:
            second_ratio = float(pm[j] / (peak + EPS))
            break
    h2 = 2.0 * peak_hz
    h2m = (f >= h2 - 0.08) & (f <= h2 + 0.08)
    h2_power = float(p[h2m].max()) if h2m.any() else 0.0
    harmonic_ratio = h2_power / (peak + EPS)
    return (peak_hz * 60.0, float(snr_db), float(peak_ratio), float(entropy),
            float(width_bpm), float(second_ratio), float(harmonic_ratio))


def _acf_features(x: np.ndarray, fs: float) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x - float(np.mean(x))
    if len(x) < 8 or float(np.dot(x, x)) < EPS:
        return 0.0, 0.0, 0.0
    ac = scipy.signal.correlate(x, x, mode="full", method="fft")[len(x) - 1:]
    ac = ac / (float(ac[0]) + EPS)
    lag_lo = max(1, int(np.floor(fs * 60.0 / HR_MAX)))
    lag_hi = min(len(ac) - 2, int(np.ceil(fs * 60.0 / HR_MIN)))
    if lag_hi <= lag_lo:
        return 0.0, 0.0, 0.0
    seg = ac[lag_lo:lag_hi + 1]
    peaks, props = scipy.signal.find_peaks(seg, prominence=0.01)
    if not len(peaks):
        j = int(np.argmax(seg))
        peak, prom = float(seg[j]), 0.0
    else:
        order = np.argsort(seg[peaks])[::-1]
        j = int(peaks[order[0]])
        peak = float(seg[j])
        prom = float(props["prominences"][order[0]])
    lag = lag_lo + j
    bpm = 60.0 * fs / float(lag)
    return float(bpm), peak, prom


def _pulse_features(x: np.ndarray, fs: float) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < int(fs * 3):
        return 0.0, 0.0, 0.0
    distance = max(1, int(fs * 60.0 / HR_MAX))
    peaks, props = scipy.signal.find_peaks(
        x, distance=distance, prominence=0.35,
    )
    if len(peaks) < 3:
        return 0.0, 0.0, float(np.median(props.get("prominences", [0.0])))
    ibi = np.diff(peaks) / fs
    bpm = 60.0 / float(np.median(ibi))
    cv = float(np.std(ibi) / (np.mean(ibi) + EPS))
    prominence = float(np.median(props["prominences"]))
    if not (HR_MIN <= bpm <= HR_MAX):
        bpm = 0.0
    return float(bpm), cv, prominence


def _acc_features(acc: np.ndarray, fs: float) -> tuple[float, float, float, float, float]:
    acc = np.asarray(acc, dtype=np.float64)
    if acc.ndim != 2 or acc.shape[1] != 3:
        return 0.0, 0.0, 0.0, 1.0, 0.0
    mag = np.linalg.norm(acc, axis=1)
    mag = mag - float(np.mean(mag))
    rms = float(np.sqrt(np.mean(mag * mag)))
    f, p = _periodogram(mag, fs, nfft=2048)
    band = (f >= 0.5) & (f <= 3.5)
    if not band.any() or float(p[band].sum()) <= EPS:
        return rms, 0.0, 0.0, 1.0, 0.0
    fb, pb = f[band], p[band]
    k = int(np.argmax(pb))
    peak_hz = _interpolated_peak(fb, pb, k)
    ratio = float(pb[k] / (float(pb.sum()) + EPS))
    pn = pb / (float(pb.sum()) + EPS)
    entropy = -float(np.sum(pn * np.log(pn + EPS))) / np.log(max(2, len(pn)))
    return rms, float(peak_hz), ratio, float(entropy), float(peak_hz * 60.0)


def _coherence_features(ppg: np.ndarray, acc_mag: np.ndarray,
                        fs: float, step_hz: float) -> tuple[float, float]:
    try:
        nperseg = min(256, len(ppg))
        f, coh = scipy.signal.coherence(
            ppg, acc_mag, fs=fs, nperseg=nperseg,
            noverlap=nperseg // 2, window="hann",
        )
        band = (f >= 0.5) & (f <= 3.5)
        max_coh = float(np.nanmax(coh[band])) if band.any() else 0.0
        if step_hz > 0:
            local = np.abs(f - step_hz) <= 0.12
            at_step = float(np.nanmax(coh[local])) if local.any() else 0.0
        else:
            at_step = 0.0
        return max_coh, at_step
    except Exception:
        return 0.0, 0.0


def extract_features(ppg_morph: np.ndarray, ppg_hr: np.ndarray,
                     acc: np.ndarray, fs: float = FS,
                     motion_threshold: float = 30.0) -> np.ndarray:
    """Extract one robust feature row from one window.

    PPG absolute DC and amplitude are deliberately excluded. All PPG-derived
    features operate on per-window median/MAD-normalized waveforms.
    """
    morph_n, morph_scale = _robust_normalize(ppg_morph)
    hr_n, hr_scale = _robust_normalize(ppg_hr)

    psd = _spectral_features(hr_n, fs)
    acf = _acf_features(hr_n, fs)
    pulse = _pulse_features(morph_n, fs)

    acc = np.asarray(acc, dtype=np.float64)
    if acc.ndim == 2 and acc.shape[0] == 3 and acc.shape[1] != 3:
        acc = acc.T
    acc_rms, acc_peak_hz, acc_peak_ratio, acc_entropy, acc_step_bpm = _acc_features(acc, fs)
    acc_mag = np.linalg.norm(acc, axis=1) if acc.ndim == 2 and acc.shape[1] == 3 else np.zeros(len(hr_n))
    coh_max, coh_step = _coherence_features(hr_n, acc_mag, fs, acc_peak_hz)

    motion_flag = float(acc_rms >= motion_threshold)
    if motion_flag:
        anc = _nlms_cancel(hr_n, acc)
    else:
        anc = hr_n.copy()
    anc_n, _ = _robust_normalize(anc)
    anc_psd = _spectral_features(anc_n, fs)
    anc_acf = _acf_features(anc_n, fs)
    anc_energy_ratio = float(np.mean(anc * anc) / (np.mean(hr_n * hr_n) + EPS))

    skew = _safe(scipy.stats.skew(morph_n, bias=False))
    kurt = _safe(scipy.stats.kurtosis(morph_n, bias=False))
    zcr = float(np.mean(np.diff(np.signbit(hr_n)) != 0))
    flat = float(np.mean(np.abs(np.diff(morph_n)) < 0.01))
    deriv_rms = float(np.sqrt(np.mean(np.diff(morph_n) ** 2)))
    # Ratio of robust scales across two fixed filter bands; invariant to a
    # common absolute PPG gain while still describing spectral shape.
    band_ratio = float((hr_scale / (morph_scale + EPS)) ** 2)
    psd_acf_gap = abs(psd[0] - acf[0]) if psd[0] > 0 and acf[0] > 0 else 0.0
    hr_step_gap = abs(psd[0] - acc_step_bpm) if psd[0] > 0 and acc_step_bpm > 0 else 0.0

    values = [
        *psd, *acf, psd_acf_gap, *pulse,
        anc_psd[0], anc_psd[1], anc_acf[0], anc_energy_ratio,
        skew, kurt, zcr, flat, deriv_rms, band_ratio,
        acc_rms, acc_peak_hz, acc_peak_ratio, acc_entropy,
        coh_max, coh_step, hr_step_gap, motion_flag,
    ]
    arr = np.asarray(values, dtype=np.float64)
    if arr.size != len(FEATURE_NAMES):
        raise RuntimeError(f"Feature count mismatch: {arr.size} != {len(FEATURE_NAMES)}")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
