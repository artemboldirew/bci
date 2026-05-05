"""Signal filtering helpers for EEG/P300."""

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt


def design_filter(fs, l_freq, h_freq, order=4):
    nyq = 0.5 * fs
    if h_freq >= nyq:
        h_freq = nyq - 1e-3
    if l_freq <= 0 and h_freq <= 0:
        return None
    if l_freq <= 0:
        return butter(order, h_freq / nyq, btype="low", output="sos")
    if h_freq <= 0 or h_freq >= nyq:
        return butter(order, l_freq / nyq, btype="high", output="sos")
    if l_freq >= h_freq:
        return None
    return butter(order, [l_freq / nyq, h_freq / nyq], btype="band", output="sos")


def notch_filter(data, fs, notch_freq=50.0, q=30.0, axis=-1):
    b, a = iirnotch(notch_freq, q, fs)
    from scipy.signal import filtfilt
    return filtfilt(b, a, np.asarray(data, dtype=np.float64), axis=axis)


def bandpass_filter(data, fs, l_freq, h_freq, order=4, axis=-1):
    sos = design_filter(fs, l_freq, h_freq, order=order)
    x = np.asarray(data, dtype=np.float64)
    if sos is None or x.shape[axis] <= 12:
        return x
    return sosfiltfilt(sos, x, axis=axis)


def apply_p300_filters(data, fs, l_freq, h_freq, notch_freq=50.0):
    x = bandpass_filter(data, fs, l_freq, h_freq, order=4, axis=-1)
    try:
        x = notch_filter(x, fs, notch_freq=notch_freq, axis=-1)
    except Exception:
        pass
    return x
