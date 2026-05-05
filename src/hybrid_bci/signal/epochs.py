"""Epoch extraction and preprocessing for P300."""

import numpy as np
from .filters import apply_p300_filters


def extract_epoch_from_buffer(times, samples, marker_ts, fs, tmin_s, tmax_s):
    if times.size == 0 or samples.size == 0:
        return None, None
    n_pts = int(round((tmax_s - tmin_s) * fs)) + 1
    rel_t = np.linspace(tmin_s, tmax_s, n_pts, dtype=np.float64)
    target_t = marker_ts + rel_t
    if target_t[0] < times[0] or target_t[-1] > times[-1]:
        return None, None
    epoch = np.vstack([np.interp(target_t, times, samples[:, ch]) for ch in range(samples.shape[1])])
    return rel_t, epoch


def baseline_correct_epochs(epochs, rel_t):
    base_mask = rel_t < 0
    if not np.any(base_mask):
        return epochs
    return epochs - epochs[:, :, base_mask].mean(axis=-1, keepdims=True)


def prepare_p300_epochs(epochs, fs, rel_t, l_freq, h_freq, reject_uv, notch_freq=50.0):
    x = np.asarray(epochs, dtype=np.float64)
    if x.size == 0:
        return x, np.array([], dtype=bool)
    x = apply_p300_filters(x, fs, l_freq, h_freq, notch_freq=notch_freq)
    x = baseline_correct_epochs(x, np.asarray(rel_t, dtype=np.float64))
    keep = np.ones(x.shape[0], dtype=bool)
    if reject_uv > 0:
        keep = np.max(np.ptp(x, axis=-1), axis=1) <= reject_uv
        x = x[keep]
    return x, keep
