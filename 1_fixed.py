import sys
import time
import csv
import math
import threading
import queue
from datetime import datetime
from collections import deque

import numpy as np
from scipy.stats import spearmanr
from scipy.signal import butter, filtfilt

from pylsl import StreamInlet, resolve_streams

try:
    import winsound
except Exception:
    winsound = None

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QListWidget, QLabel, QMessageBox,
    QDoubleSpinBox, QSpinBox, QComboBox, QCheckBox,
    QScrollArea, QGroupBox, QFileDialog, QGridLayout
)
from PyQt5.QtCore import QTimer, Qt

import pyqtgraph as pg
from pyqtgraph import GraphicsLayoutWidget

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


CHANNEL_NAMES = [
    "FP1-A1", "FP2-A2",
    "F3-A1",  "F4-A2",
    "C3-A1",  "C4-A2",
    "P3-A1",  "P4-A2",
    "O1-A1",  "O2-A2",
    "F7-A1",  "F8-A2",
    "T3-A1",  "T4-A2",
    "T5-A1",  "T6-A2",
    "ECG"
]
N_CH = len(CHANNEL_NAMES)
EEG_CHANNEL_NAMES = [ch for ch in CHANNEL_NAMES if ch != "ECG"]
EEG_CHANNEL_INDICES = [i for i, ch in enumerate(CHANNEL_NAMES) if ch != "ECG"]
MAX_P300_EPOCHS = 300
GUI_FPS = 25
DISPLAY_SEC = 5
LOG_FLUSH_N = 50
TEST_STREAM_LABEL = "[TEST MODE] Simulated EEG stream"
TEST_MARKER_LABEL = "[TEST MODE] Internal P300 markers"
DEFAULT_TARGET_MARKER = "Target"
DEFAULT_NONTARGET_MARKER = "NonTarget"


def ch_color(i):
    return pg.intColor(i, hues=max(N_CH, 1))


def normalize_marker_label(label):
    if isinstance(label, (list, tuple, np.ndarray)):
        if len(label) == 0:
            return ""
        label = label[0]
    if isinstance(label, bytes):
        try:
            label = label.decode("utf-8", errors="ignore")
        except Exception:
            label = str(label)
    return str(label).strip()


def label_matches(label, expected):
    return normalize_marker_label(label).casefold() == normalize_marker_label(expected).casefold()


def safe_float(text, default):
    try:
        return float(text)
    except Exception:
        return float(default)


def stream_looks_like_marker(info):
    try:
        stype = (info.type() or "").strip().casefold()
    except Exception:
        stype = ""
    try:
        name = (info.name() or "").strip().casefold()
    except Exception:
        name = ""
    try:
        cc = int(info.channel_count())
    except Exception:
        cc = 0
    try:
        srate = float(info.nominal_srate())
    except Exception:
        srate = 0.0

    marker_types = {"markers", "marker", "events", "event", "stim", "trigger", "triggers"}
    if stype in marker_types:
        return True
    if "marker" in name or "trigger" in name or "event" in name:
        return True
    if cc == 1 and (srate == 0.0 or stype == ""):
        return True
    return False


class TestInlet:
    """Генератор тестового EEG-потока с внутренней поддержкой синтетического P300."""

    def __init__(self, fs=250, n_ch=N_CH):
        self.fs = fs
        self.n_ch = n_ch
        self.phase = np.zeros(n_ch, dtype=np.float64)
        self.freqs = np.array([
            10.0, 11.0, 8.0, 12.0, 9.5, 10.5, 7.5, 13.0,
            6.0, 14.0, 9.0, 11.5, 8.5, 12.5, 7.0, 13.5, 1.2
        ], dtype=np.float64)
        if len(self.freqs) < n_ch:
            extra = np.linspace(5.0, 15.0, n_ch - len(self.freqs))
            self.freqs = np.concatenate([self.freqs, extra])
        self.amps = np.linspace(20.0, 60.0, n_ch)
        self.start_time = time.time()
        self.sample_index = 0
        self.lock = threading.Lock()
        self.pending_erp = []
        self.common_kernel, self.target_kernel, self.common_weights, self.target_weights = self._build_p300_kernels()

    def _build_p300_kernels(self):
        t = np.arange(0.0, 0.8, 1.0 / self.fs)

        def gauss(mu, sigma, amp):
            return amp * np.exp(-0.5 * ((t - mu) / sigma) ** 2)

        common_kernel = gauss(0.10, 0.025, 3.0) - gauss(0.17, 0.03, 2.2)
        target_kernel = gauss(0.32, 0.06, 8.0) + gauss(0.42, 0.09, 5.0)

        common_weights = np.full(self.n_ch, 0.2, dtype=np.float64)
        target_weights = np.full(self.n_ch, 0.15, dtype=np.float64)
        weight_map_common = {
            "FP1-A1": 0.2, "FP2-A2": 0.2,
            "F3-A1": 0.5, "F4-A2": 0.5,
            "C3-A1": 0.8, "C4-A2": 0.8,
            "P3-A1": 1.0, "P4-A2": 1.0,
            "O1-A1": 0.5, "O2-A2": 0.5,
            "F7-A1": 0.25, "F8-A2": 0.25,
            "T3-A1": 0.2, "T4-A2": 0.2,
            "T5-A1": 0.35, "T6-A2": 0.35,
            "ECG": 0.0,
        }
        weight_map_target = {
            "FP1-A1": 0.15, "FP2-A2": 0.15,
            "F3-A1": 0.45, "F4-A2": 0.45,
            "C3-A1": 0.8, "C4-A2": 0.8,
            "P3-A1": 1.45, "P4-A2": 1.45,
            "O1-A1": 0.4, "O2-A2": 0.4,
            "F7-A1": 0.2, "F8-A2": 0.2,
            "T3-A1": 0.15, "T4-A2": 0.15,
            "T5-A1": 0.35, "T6-A2": 0.35,
            "ECG": 0.0,
        }
        for i, ch in enumerate(CHANNEL_NAMES[:self.n_ch]):
            common_weights[i] = weight_map_common.get(ch, common_weights[i])
            target_weights[i] = weight_map_target.get(ch, target_weights[i])
        return common_kernel, target_kernel, common_weights, target_weights

    def push_marker(self, label):
        label = normalize_marker_label(label)
        with self.lock:
            start_idx = self.sample_index + max(1, int(0.02 * self.fs))
            self.pending_erp.append({
                "start_idx": start_idx,
                "kernel": self.common_kernel.copy(),
                "weights": self.common_weights.copy(),
            })
            if label_matches(label, DEFAULT_TARGET_MARKER):
                self.pending_erp.append({
                    "start_idx": start_idx,
                    "kernel": self.target_kernel.copy(),
                    "weights": self.target_weights.copy(),
                })
            ts = self.start_time + start_idx / self.fs
        return ts

    def pull_chunk(self, timeout=0.02, max_samples=256):
        chunk_len = max(1, min(int(self.fs * timeout), 32))
        times = []
        chunk = []
        with self.lock:
            for _ in range(chunk_len):
                t = self.sample_index / self.fs
                base = self.amps * np.sin(2 * np.pi * self.freqs[:self.n_ch] * t + self.phase)
                drift = 8.0 * np.sin(2 * np.pi * 0.3 * t)
                noise = np.random.normal(0, 2.5, self.n_ch)
                sample = base + drift + noise
                if self.n_ch >= 2:
                    shared = 5.0 * np.sin(2 * np.pi * 10.0 * t)
                    sample[0] += shared
                    sample[1] += shared

                next_pending = []
                for ev in self.pending_erp:
                    k = self.sample_index - ev["start_idx"]
                    if k < 0:
                        next_pending.append(ev)
                        continue
                    if k < len(ev["kernel"]):
                        sample += ev["kernel"][k] * ev["weights"]
                        next_pending.append(ev)
                self.pending_erp = next_pending

                chunk.append(sample.tolist())
                times.append(self.start_time + t)
                self.sample_index += 1
        time.sleep(timeout)
        return chunk, times


class DataThread(threading.Thread):
    def __init__(self, inlet, fs, log_file, log_writer,
                 disp_lock, disp_buffers, corr_job_q,
                 save_indices=None, live_buffer_sec=60):
        super().__init__(daemon=True)
        self.inlet = inlet
        self.fs = fs
        self.log_file = log_file
        self.log_writer = log_writer
        self.disp_lock = disp_lock
        self.disp_buffers = disp_buffers
        self.corr_job_q = corr_job_q
        self.save_indices = list(save_indices) if save_indices is not None else list(range(N_CH))

        self.running = True
        self.corr_active = False
        self.window_size = 500
        self.step_size = 50
        self.corr_ring = deque()
        self.samples_step = 0

        self.rgb_active = False
        self.rgb_rings = [deque() for _ in range(6)]
        self.rgb_ch_idx = list(range(6))
        self._flush_cnt = 0

        self.live_lock = threading.Lock()
        self.live_times = deque(maxlen=max(int(fs * live_buffer_sec), int(fs * 20)))
        self.live_samples = deque(maxlen=max(int(fs * live_buffer_sec), int(fs * 20)))

    def run(self):
        while self.running:
            chunk, timestamps = self.inlet.pull_chunk(timeout=0.02, max_samples=256)
            if not chunk:
                continue

            rows = []
            disp_batch = {ch: [] for ch in CHANNEL_NAMES}
            live_t = []
            live_s = []

            for sample, ts in zip(chunk, timestamps):
                t = ts if ts else time.time()
                row = [f"{t:.6f}"]
                for i in self.save_indices:
                    v = sample[i] if i < len(sample) else 0.0
                    row.append(f"{v:.4f}")
                rows.append(row)

                for i, ch in enumerate(CHANNEL_NAMES):
                    if i < len(sample):
                        disp_batch[ch].append(sample[i])

                if self.corr_active:
                    self.corr_ring.append(sample)
                    self.samples_step += 1
                    if self.samples_step >= self.step_size:
                        self.samples_step = 0
                        if len(self.corr_ring) >= self.window_size:
                            try:
                                self.corr_job_q.put_nowait((list(self.corr_ring), t))
                            except queue.Full:
                                pass

                if self.rgb_active:
                    for k, ci in enumerate(self.rgb_ch_idx):
                        if ci < len(sample):
                            self.rgb_rings[k].append(sample[ci])

                live_t.append(t)
                live_s.append(sample[:N_CH])

            for row in rows:
                if self.log_writer is not None:
                    self.log_writer.writerow(row)
            self._flush_cnt += len(rows)
            if self._flush_cnt >= LOG_FLUSH_N and self.log_file is not None:
                self.log_file.flush()
                self._flush_cnt = 0

            with self.disp_lock:
                for ch in CHANNEL_NAMES:
                    self.disp_buffers[ch].extend(disp_batch[ch])

            with self.live_lock:
                self.live_times.extend(live_t)
                self.live_samples.extend(live_s)

    def stop(self):
        self.running = False

    def set_corr(self, active, window_size=500, step_size=50):
        self.window_size = window_size
        self.step_size = step_size
        self.corr_ring = deque(maxlen=window_size)
        self.samples_step = 0
        self.corr_active = active

    def set_rgb(self, active, ch_indices, window_size=500):
        self.rgb_ch_idx = ch_indices
        self.rgb_rings = [deque(maxlen=window_size) for _ in range(6)]
        self.rgb_active = active

    def get_live_snapshot(self):
        with self.live_lock:
            if not self.live_times:
                return np.array([], dtype=np.float64), np.empty((0, 0), dtype=np.float64)
            times = np.asarray(self.live_times, dtype=np.float64)
            samples = np.asarray(self.live_samples, dtype=np.float64)
        return times, samples


class CorrThread(threading.Thread):
    def __init__(self, i1, i2, job_q, result_q, corr_file, corr_writer, lock):
        super().__init__(daemon=True)
        self.i1 = i1
        self.i2 = i2
        self.job_q = job_q
        self.result_q = result_q
        self.corr_file = corr_file
        self.corr_writer = corr_writer
        self.lock = lock
        self.running = True

    def run(self):
        while self.running:
            try:
                window, t = self.job_q.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                x = np.array([s[self.i1] for s in window if self.i1 < len(s)], dtype=np.float64)
                y = np.array([s[self.i2] for s in window if self.i2 < len(s)], dtype=np.float64)
            except Exception:
                continue

            if len(x) < 2 or len(y) < 2:
                continue

            if np.all(x == x[0]) or np.all(y == y[0]):
                r = 0.0
            else:
                r, _ = spearmanr(x, y)
                if not np.isfinite(r):
                    r = 0.0

            with self.lock:
                if self.corr_writer:
                    self.corr_writer.writerow([f"{t:.6f}", f"{r:.6f}"])
                    self.corr_file.flush()

            try:
                self.result_q.put_nowait((r, t))
            except queue.Full:
                pass

    def stop(self):
        self.running = False


class CorrelationWindow(QWidget):
    MAXLEN = 50

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Spearman correlation (online)")
        self.resize(600, 300)

        layout = QVBoxLayout(self)
        self.plot = pg.PlotWidget()
        self.plot.setYRange(-1, 1)
        self.plot.showGrid(x=True, y=True)
        self.plot.setLabel("left", "R")
        self.plot.setLabel("bottom", "Window #")
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()

        self.curve = self.plot.plot(pen=pg.mkPen("y", width=2))
        layout.addWidget(self.plot)

        self._thr_pos = pg.InfiniteLine(angle=0, pen=pg.mkPen('g', width=1, style=Qt.DashLine))
        self._thr_neg = pg.InfiniteLine(angle=0, pen=pg.mkPen('g', width=1, style=Qt.DashLine))
        self.plot.addItem(self._thr_pos)
        self.plot.addItem(self._thr_neg)
        self._thr_pos.setVisible(False)
        self._thr_neg.setVisible(False)

        self._ys = np.full(self.MAXLEN, np.nan, dtype=np.float32)
        self._ptr = 0
        self._cnt = 0
        self._idx = 0

    def add_point(self, r):
        self._ys[self._ptr] = r
        self._ptr = (self._ptr + 1) % self.MAXLEN
        self._cnt = min(self._cnt + 1, self.MAXLEN)
        self._idx += 1
        if self._cnt < self.MAXLEN:
            ys = self._ys[:self._cnt]
            xs = np.arange(self._idx - self._cnt, self._idx, dtype=np.int32)
        else:
            ys = np.roll(self._ys, -self._ptr)
            xs = np.arange(self._idx - self.MAXLEN, self._idx, dtype=np.int32)
        self.curve.setData(xs, ys)

    def set_threshold_lines(self, mode, val1, val2=None):
        if mode == "abs":
            self._thr_pos.setValue(val1)
            self._thr_neg.setValue(-val1)
            self._thr_pos.setVisible(True)
            self._thr_neg.setVisible(True)
        elif mode == "range":
            self._thr_pos.setValue(val2)
            self._thr_neg.setValue(val1)
            self._thr_pos.setVisible(True)
            self._thr_neg.setVisible(True)
        else:
            self._thr_pos.setVisible(False)
            self._thr_neg.setVisible(False)

    def reset(self):
        self._ys[:] = np.nan
        self._ptr = 0
        self._cnt = 0
        self._idx = 0
        self.curve.setData([], [])


class MarkerThread(threading.Thread):
    def __init__(self, inlet, result_q):
        super().__init__(daemon=True)
        self.inlet = inlet
        self.result_q = result_q
        self.running = True

    def run(self):
        while self.running:
            try:
                chunk, timestamps = self.inlet.pull_chunk(timeout=0.05, max_samples=64)
            except Exception:
                time.sleep(0.05)
                continue
            if not chunk:
                continue
            for sample, ts in zip(chunk, timestamps):
                label = normalize_marker_label(sample)
                if not label:
                    continue
                try:
                    self.result_q.put_nowait((label, float(ts) if ts else time.time(), "lsl"))
                except queue.Full:
                    pass

    def stop(self):
        self.running = False


class TestMarkerThread(threading.Thread):
    def __init__(self, test_inlet, result_q, target_label=DEFAULT_TARGET_MARKER, nontarget_label=DEFAULT_NONTARGET_MARKER):
        super().__init__(daemon=True)
        self.test_inlet = test_inlet
        self.result_q = result_q
        self.target_label = target_label
        self.nontarget_label = nontarget_label
        self.running = True

    def run(self):
        rng = np.random.default_rng()
        while self.running:
            label = self.target_label if rng.random() < 0.2 else self.nontarget_label
            ts = self.test_inlet.push_marker(label)
            try:
                self.result_q.put_nowait((label, ts, "test"))
            except queue.Full:
                pass
            time.sleep(1.0)

    def stop(self):
        self.running = False


def design_filter(fs, l_freq, h_freq, order=4):
    nyq = 0.5 * fs
    if h_freq >= nyq:
        h_freq = nyq - 1e-3
    if l_freq <= 0 and h_freq <= 0:
        return None, None
    if l_freq <= 0:
        b, a = butter(order, h_freq / nyq, btype="low")
    elif h_freq <= 0 or h_freq >= nyq:
        b, a = butter(order, l_freq / nyq, btype="high")
    else:
        if l_freq >= h_freq:
            return None, None
        b, a = butter(order, [l_freq / nyq, h_freq / nyq], btype="band")
    return b, a


def extract_epoch_from_buffer(times, samples, marker_ts, fs, tmin_s, tmax_s):
    if times.size == 0 or samples.size == 0:
        return None, None
    n_pts = int(round((tmax_s - tmin_s) * fs)) + 1
    rel_t = np.linspace(tmin_s, tmax_s, n_pts, dtype=np.float64)
    target_t = marker_ts + rel_t
    if target_t[0] < times[0] or target_t[-1] > times[-1]:
        return None, None
    epoch = np.vstack([
        np.interp(target_t, times, samples[:, ch])
        for ch in range(samples.shape[1])
    ])
    return rel_t, epoch


class P300Analyzer:
    @staticmethod
    def prepare_epochs(epochs, fs, rel_t, l_freq, h_freq, reject_uv):
        x = np.asarray(epochs, dtype=np.float64)
        if x.size == 0:
            return x, np.array([], dtype=bool)
        b, a = design_filter(fs, l_freq, h_freq)
        if b is not None and a is not None and x.shape[-1] > 12:
            try:
                x = filtfilt(b, a, x, axis=-1)
            except Exception:
                pass
        base_mask = rel_t < 0
        if np.any(base_mask):
            x = x - x[:, :, base_mask].mean(axis=-1, keepdims=True)
        keep = np.ones(x.shape[0], dtype=bool)
        if reject_uv > 0:
            ptp = x.ptp(axis=-1)
            keep = np.max(ptp, axis=1) <= reject_uv
            x = x[keep]
        return x, keep

    @staticmethod
    def train(epochs, labels, test_size=0.25, random_state=42):
        y = np.asarray(labels, dtype=np.int32)
        x = np.asarray(epochs, dtype=np.float64)
        if x.ndim != 3 or len(y) != x.shape[0]:
            raise ValueError("Invalid P300 data shape")
        x2 = x.reshape(x.shape[0], -1)
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ])

        unique, counts = np.unique(y, return_counts=True)
        count_map = {int(k): int(v) for k, v in zip(unique, counts)}
        n_target = count_map.get(1, 0)
        n_nontarget = count_map.get(0, 0)
        min_class = min(n_target, n_nontarget) if count_map else 0

        metrics = {
            "n_epochs_total": int(len(y)),
            "n_target": int(n_target),
            "n_nontarget": int(n_nontarget),
            "accuracy": None,
            "balanced_accuracy": None,
            "roc_auc": None,
            "confusion_matrix": [[0, 0], [0, 0]],
            "cv_balanced_accuracy_mean": None,
            "cv_balanced_accuracy_std": None,
        }

        if len(unique) < 2 or min_class < 2 or len(y) < 6:
            clf.fit(x2, y)
            return clf, metrics, np.array([], dtype=np.int32), np.array([], dtype=np.int32)

        x_train, x_test, y_train, y_test = train_test_split(
            x2, y,
            test_size=min(max(test_size, 0.1), 0.5),
            random_state=random_state,
            stratify=y,
        )
        clf.fit(x_train, y_train)
        y_pred = clf.predict(x_test)
        metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_test, y_pred))
        metrics["confusion_matrix"] = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
        try:
            if hasattr(clf, "predict_proba"):
                y_score = clf.predict_proba(x_test)[:, 1]
            else:
                y_score = clf.decision_function(x_test)
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_score))
        except Exception:
            metrics["roc_auc"] = None
        try:
            n_splits = min(5, min_class)
            if n_splits >= 2:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
                cv_scores = cross_val_score(clf, x2, y, cv=cv, scoring="balanced_accuracy")
                metrics["cv_balanced_accuracy_mean"] = float(np.mean(cv_scores))
                metrics["cv_balanced_accuracy_std"] = float(np.std(cv_scores))
        except Exception:
            metrics["cv_balanced_accuracy_mean"] = None
            metrics["cv_balanced_accuracy_std"] = None
        return clf, metrics, y_test, y_pred

    @staticmethod
    def analyze(epochs, labels, fs, rel_t, l_freq, h_freq, reject_uv, display_idx=0, min_epochs=12):
        epochs = np.asarray(epochs, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int32)
        if epochs.ndim != 3 or epochs.shape[0] < min_epochs:
            return None

        prepared, keep = P300Analyzer.prepare_epochs(epochs, fs, rel_t, l_freq, h_freq, reject_uv)
        if prepared.size == 0:
            return None
        labels = labels[keep]
        if prepared.shape[0] < min_epochs or len(np.unique(labels)) < 2:
            return None

        display_idx = int(np.clip(display_idx, 0, prepared.shape[1] - 1))
        target_curve = prepared[labels == 1, display_idx, :].mean(axis=0)
        nontarget_curve = prepared[labels == 0, display_idx, :].mean(axis=0)
        diff_curve = target_curve - nontarget_curve
        clf, metrics, _, _ = P300Analyzer.train(prepared, labels)

        last_score = None
        try:
            x2 = prepared.reshape(prepared.shape[0], -1)
            if hasattr(clf, "decision_function"):
                scores = clf.decision_function(x2)
                if np.ndim(scores) > 0:
                    last_score = float(scores[-1])
            elif hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(x2)
                if probs.ndim == 2 and probs.shape[1] > 1:
                    last_score = float(probs[-1, 1])
        except Exception:
            last_score = None

        return {
            "rel_t": np.asarray(rel_t, dtype=np.float64),
            "target_curve": np.asarray(target_curve, dtype=np.float64),
            "nontarget_curve": np.asarray(nontarget_curve, dtype=np.float64),
            "diff_curve": np.asarray(diff_curve, dtype=np.float64),
            "metrics": metrics,
            "last_trial_score": last_score,
            "last_trial_label": int(labels[-1]),
        }


class P300Thread(threading.Thread):
    def __init__(self, job_q, result_q):
        super().__init__(daemon=True)
        self.job_q = job_q
        self.result_q = result_q
        self.running = True

    def run(self):
        while self.running:
            try:
                job = self.job_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if not isinstance(job, dict):
                continue
            try:
                result = P300Analyzer.analyze(**job)
            except Exception:
                result = None
            if result is None:
                continue
            try:
                while self.result_q.qsize() > 1:
                    self.result_q.get_nowait()
            except Exception:
                pass
            try:
                self.result_q.put_nowait(result)
            except queue.Full:
                pass

    def stop(self):
        self.running = False


class P300Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("P300 viewer")
        self.resize(900, 700)
        layout = QVBoxLayout(self)

        self.info_label = QLabel("P300 is idle")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        self.erp_plot = pg.PlotWidget()
        self.erp_plot.showGrid(x=True, y=True)
        self.erp_plot.setLabel("left", "uV")
        self.erp_plot.setLabel("bottom", "Time (s)")
        self.erp_plot.addLegend()
        self.erp_target = self.erp_plot.plot(pen=pg.mkPen('c', width=2), name='Target')
        self.erp_nontarget = self.erp_plot.plot(pen=pg.mkPen('m', width=2), name='NonTarget')
        self.erp_diff = self.erp_plot.plot(pen=pg.mkPen('y', width=2), name='Difference')
        self.erp_plot.addItem(pg.InfiniteLine(pos=0.3, angle=90, pen=pg.mkPen('g', style=Qt.DashLine)))
        self.erp_plot.addItem(pg.InfiniteLine(pos=0.6, angle=90, pen=pg.mkPen('g', style=Qt.DashLine)))
        layout.addWidget(self.erp_plot, stretch=2)

        self.score_plot = pg.PlotWidget()
        self.score_plot.showGrid(x=True, y=True)
        self.score_plot.setLabel("left", "Balanced acc")
        self.score_plot.setLabel("bottom", "Update #")
        self.score_plot.setYRange(0, 1)
        self.score_curve = self.score_plot.plot(pen=pg.mkPen('w', width=2))
        layout.addWidget(self.score_plot, stretch=1)
        self.score_hist = []

    def reset(self):
        self.info_label.setText("P300 is idle")
        self.erp_target.setData([], [])
        self.erp_nontarget.setData([], [])
        self.erp_diff.setData([], [])
        self.score_hist = []
        self.score_curve.setData([], [])

    def update_result(self, result):
        rel_t = result.get("rel_t", np.array([]))
        target = result.get("target_curve", np.array([]))
        nontarget = result.get("nontarget_curve", np.array([]))
        diff = result.get("diff_curve", np.array([]))
        self.erp_target.setData(rel_t, target)
        self.erp_nontarget.setData(rel_t, nontarget)
        self.erp_diff.setData(rel_t, diff)

        metrics = result.get("metrics", {})
        last_score = result.get("last_trial_score")
        counts_text = (
            f"Epochs: {metrics.get('n_epochs_total')} | "
            f"Target: {metrics.get('n_target')} | NonTarget: {metrics.get('n_nontarget')}\n"
            f"Accuracy: {metrics.get('accuracy')} | Balanced accuracy: {metrics.get('balanced_accuracy')} | "
            f"ROC AUC: {metrics.get('roc_auc')}\n"
            f"CV mean: {metrics.get('cv_balanced_accuracy_mean')} | CV std: {metrics.get('cv_balanced_accuracy_std')}\n"
            f"Last trial score: {last_score} | Confusion matrix: {metrics.get('confusion_matrix')}"
        )
        self.info_label.setText(counts_text)

        ba = metrics.get("balanced_accuracy")
        if ba is not None:
            self.score_hist.append(float(ba))
            xs = np.arange(len(self.score_hist), dtype=np.int32)
            ys = np.asarray(self.score_hist, dtype=np.float32)
            self.score_curve.setData(xs, ys)



class P300StimulusWindow(QWidget):
    def __init__(self, flash_callback=None):
        super().__init__()
        self.setWindowTitle("P300 stimulator")
        self.resize(520, 420)
        self.flash_callback = flash_callback
        self.running = False
        self.flash_ms = 180
        self.pause_ms = 420
        self.target_index = 0
        self.last_index = -1

        layout = QVBoxLayout(self)
        self.info_label = QLabel("P300 stimulator is idle")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        grid = QGridLayout()
        self.tiles = []
        names = ["Tile 1", "Tile 2", "Tile 3", "Tile 4", "Tile 5", "Tile 6"]
        for i, name in enumerate(names):
            lbl = QLabel(name)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setMinimumSize(130, 85)
            lbl.setStyleSheet(self._tile_style(False, i == self.target_index))
            self.tiles.append(lbl)
            grid.addWidget(lbl, i // 3, i % 3)
        layout.addLayout(grid)

        controls = QGridLayout()
        controls.addWidget(QLabel("Target tile"), 0, 0)
        self.target_combo = QComboBox()
        self.target_combo.addItems([str(i + 1) for i in range(6)])
        controls.addWidget(self.target_combo, 0, 1)
        controls.addWidget(QLabel("Flash ms"), 0, 2)
        self.flash_spin = QSpinBox()
        self.flash_spin.setRange(50, 2000)
        self.flash_spin.setValue(self.flash_ms)
        controls.addWidget(self.flash_spin, 0, 3)
        controls.addWidget(QLabel("Pause ms"), 1, 0)
        self.pause_spin = QSpinBox()
        self.pause_spin.setRange(50, 3000)
        self.pause_spin.setValue(self.pause_ms)
        controls.addWidget(self.pause_spin, 1, 1)
        layout.addLayout(controls)

        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("Start stimulator")
        self.btn_stop = QPushButton("Stop stimulator")
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_stop)
        layout.addLayout(btn_row)

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._schedule_flash)
        self.flash_timer = QTimer(self)
        self.flash_timer.setSingleShot(True)
        self.flash_timer.timeout.connect(self._clear_flash)

        self.target_combo.currentIndexChanged.connect(self._on_target_changed)
        self.btn_start.clicked.connect(self.start)
        self.btn_stop.clicked.connect(self.stop)
        self._refresh_tiles()

    @staticmethod
    def _tile_style(active, is_target):
        bg = '#ffd54f' if active else ('#263238' if is_target else '#37474f')
        fg = '#111111' if active else 'white'
        border = '3px solid #ff5252' if is_target else '2px solid #90a4ae'
        return f"background:{bg}; color:{fg}; border:{border}; border-radius:10px; font-size:20px; font-weight:600;"

    def _on_target_changed(self, idx):
        self.target_index = max(0, int(idx))
        self._refresh_tiles()

    def _refresh_tiles(self, active_index=None):
        for i, lbl in enumerate(self.tiles):
            lbl.setStyleSheet(self._tile_style(i == active_index, i == self.target_index))

    def start(self):
        self.running = True
        self.flash_ms = self.flash_spin.value()
        self.pause_ms = self.pause_spin.value()
        self.info_label.setText(f"P300 stimulator is running | target tile = {self.target_index + 1}")
        self._schedule_flash()

    def stop(self):
        self.running = False
        self.timer.stop()
        self.flash_timer.stop()
        self.last_index = -1
        self._refresh_tiles()
        self.info_label.setText("P300 stimulator is idle")

    def _schedule_flash(self):
        if not self.running:
            return
        import random
        choices = list(range(len(self.tiles)))
        if len(choices) > 1 and self.last_index in choices:
            choices.remove(self.last_index)
        idx = random.choice(choices)
        self.last_index = idx
        self._refresh_tiles(active_index=idx)
        is_target = idx == self.target_index
        label = DEFAULT_TARGET_MARKER if is_target else DEFAULT_NONTARGET_MARKER
        self.info_label.setText(
            f"P300 stimulator is running | flash tile = {idx + 1} | {'target' if is_target else 'non-target'}"
        )
        if callable(self.flash_callback):
            self.flash_callback(label, idx)
        self.flash_timer.start(self.flash_ms)

    def _clear_flash(self):
        self._refresh_tiles()
        if self.running:
            self.timer.start(self.pause_ms)

    def closeEvent(self, event):
        if self.p300_stim_window:
            self.p300_stim_window.close()
            self.p300_stim_window = None
        self.stop()
        super().closeEvent(event)



class WaveCorrThread(threading.Thread):
    def __init__(self, job_q, result_q):
        super().__init__(daemon=True)
        self.job_q = job_q
        self.result_q = result_q
        self.running = True

    @staticmethod
    def _corrcoef(x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.size < 2 or y.size < 2 or x.size != y.size:
            return 0.0
        x = x - np.mean(x)
        y = y - np.mean(y)
        sx = np.std(x)
        sy = np.std(y)
        if sx < 1e-12 or sy < 1e-12:
            return 0.0
        r = float(np.dot(x, y) / (len(x) * sx * sy))
        if not np.isfinite(r):
            return 0.0
        return float(np.clip(r, -1.0, 1.0))

    def run(self):
        while self.running:
            try:
                job = self.job_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if not isinstance(job, dict):
                continue
            try:
                coef = self._corrcoef(job.get("template_wave"), job.get("wave"))
                result = {
                    "ts": float(job.get("ts", time.time())),
                    "label": normalize_marker_label(job.get("label", "")),
                    "coef": coef,
                    "wave": np.asarray(job.get("wave"), dtype=np.float64),
                    "template_wave": np.asarray(job.get("template_wave"), dtype=np.float64),
                    "rel_t": np.asarray(job.get("rel_t"), dtype=np.float64),
                    "channel": str(job.get("channel", "")),
                    "template_count": int(job.get("template_count", 0)),
                }
            except Exception:
                continue
            try:
                while self.result_q.qsize() > 8:
                    self.result_q.get_nowait()
            except Exception:
                pass
            try:
                self.result_q.put_nowait(result)
            except queue.Full:
                pass

    def stop(self):
        self.running = False


class WaveCorrWindow(QWidget):
    MAXLEN = 120

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Wave-template correlation")
        self.resize(900, 700)
        layout = QVBoxLayout(self)

        self.info_label = QLabel("Wave correlation is idle")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        self.wave_plot = pg.PlotWidget()
        self.wave_plot.showGrid(x=True, y=True)
        self.wave_plot.setLabel("left", "uV")
        self.wave_plot.setLabel("bottom", "Time (s)")
        self.wave_plot.addLegend()
        self.template_curve = self.wave_plot.plot(pen=pg.mkPen('c', width=2), name='Template')
        self.current_curve = self.wave_plot.plot(pen=pg.mkPen('y', width=2), name='Current')
        layout.addWidget(self.wave_plot, stretch=2)

        self.coef_plot = pg.PlotWidget()
        self.coef_plot.showGrid(x=True, y=True)
        self.coef_plot.setLabel("left", "coef")
        self.coef_plot.setLabel("bottom", "Update #")
        self.coef_plot.setYRange(-1, 1)
        self.coef_curve = self.coef_plot.plot(pen=pg.mkPen('w', width=2))
        layout.addWidget(self.coef_plot, stretch=1)

        self._coef_hist = np.full(self.MAXLEN, np.nan, dtype=np.float32)
        self._ptr = 0
        self._cnt = 0
        self._idx = 0

    def reset(self):
        self.info_label.setText("Wave correlation is idle")
        self.template_curve.setData([], [])
        self.current_curve.setData([], [])
        self._coef_hist[:] = np.nan
        self._ptr = 0
        self._cnt = 0
        self._idx = 0
        self.coef_curve.setData([], [])

    def set_template(self, rel_t, template_wave, channel, n_avg):
        self.template_curve.setData(rel_t, template_wave)
        self.info_label.setText(
            f"Template ready | channel={channel} | averaged epochs={n_avg}"
        )

    def add_result(self, result):
        rel_t = np.asarray(result.get("rel_t", []), dtype=np.float64)
        wave = np.asarray(result.get("wave", []), dtype=np.float64)
        template = np.asarray(result.get("template_wave", []), dtype=np.float64)
        coef = result.get("coef")
        label = result.get("label")
        channel = result.get("channel")

        if rel_t.size and template.size:
            self.template_curve.setData(rel_t, template)
        if rel_t.size and wave.size:
            self.current_curve.setData(rel_t, wave)

        self._coef_hist[self._ptr] = float(coef) if coef is not None else np.nan
        self._ptr = (self._ptr + 1) % self.MAXLEN
        self._cnt = min(self._cnt + 1, self.MAXLEN)
        self._idx += 1

        if self._cnt < self.MAXLEN:
            ys = self._coef_hist[:self._cnt]
            xs = np.arange(self._idx - self._cnt, self._idx, dtype=np.int32)
        else:
            ys = np.roll(self._coef_hist, -self._ptr)
            xs = np.arange(self._idx - self.MAXLEN, self._idx, dtype=np.int32)
        self.coef_curve.setData(xs, ys)
        self.info_label.setText(
            f"Template corr | channel={channel} | label={label} | coef={coef}"
        )

class EEGViewer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LSL EEG — realtime + correlations + RGB + P300")
        self.resize(1750, 980)

        self.inlet = None
        self.streams = []
        self.fs = 250
        self.is_test_mode = False

        self.marker_inlet = None
        self.marker_streams = []
        self.marker_thread = None
        self.marker_queue = queue.Queue(maxsize=2048)
        self.marker_log_file = None
        self.marker_log_writer = None
        self.marker_log_filename = None
        self.pending_markers = []

        self.disp_lock = threading.Lock()
        self.disp_buffers = {}

        self.data_thread = None
        self.corr_thread = None

        self.log_file = None
        self.log_writer = None
        self.log_filename = None

        self.corr_active = False
        self.corr_job_q = queue.Queue(maxsize=4)
        self.corr_result_q = queue.Queue()
        self.corr_file = None
        self.corr_writer = None
        self.corr_lock = threading.Lock()
        self.corr_window = None

        self.sound_active = False
        self._tone_path = None
        if winsound is not None:
            import tempfile
            self._tone_tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            self._tone_tmp.write(self._make_tone_wav())
            self._tone_tmp.flush()
            self._tone_tmp.close()
            self._tone_path = self._tone_tmp.name

        self.rgb_active = False
        self.rgb_file = None
        self.rgb_writer = None
        self._rgb_tick_cnt = 0
        self._rgb_timer = None

        self.p300_active = False
        self.p300_epochs = []
        self.p300_labels = []
        self.last_p300_result = None
        self.p300_window = None
        self.p300_stim_window = None
        self.p300_job_q = queue.Queue(maxsize=1)
        self.p300_result_q = queue.Queue(maxsize=4)
        self.p300_worker = None

        self.wavecorr_active = False
        self.wavecorr_template_epochs = []
        self.wavecorr_template = None
        self.wavecorr_rel_t = None
        self.last_wavecorr_result = None
        self.wavecorr_window = None
        self.wavecorr_job_q = queue.Queue(maxsize=4)
        self.wavecorr_result_q = queue.Queue(maxsize=32)
        self.wavecorr_worker = None
        self.wavecorr_log_file = None
        self.wavecorr_log_writer = None
        self.wavecorr_log_filename = None

        self.plots = {}
        self.curves = {}
        self.gains = {}
        self.view_checks = {}
        self.save_checks = {}

        self._build_ui()
        self._setup_timers()
        self.refresh_streams()
        self.refresh_marker_streams()

    def _build_ui(self):
        main = QHBoxLayout(self)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(470)
        left_panel = QWidget()
        left = QVBoxLayout(left_panel)
        left.setSpacing(6)

        left.addWidget(QLabel("LSL EEG streams"))
        self.stream_list = QListWidget()
        self.stream_list.setMaximumHeight(110)
        left.addWidget(self.stream_list)

        row = QHBoxLayout()
        self.btn_refresh = QPushButton("Refresh")
        self.btn_connect = QPushButton("Connect")
        self.btn_disconnect = QPushButton("Disconnect")
        row.addWidget(self.btn_refresh)
        row.addWidget(self.btn_connect)
        row.addWidget(self.btn_disconnect)
        left.addLayout(row)

        self.stream_info = QLabel("Not connected")
        self.stream_info.setWordWrap(True)
        left.addWidget(self.stream_info)

        self.btn_refresh.clicked.connect(self.refresh_streams)
        self.btn_connect.clicked.connect(self.connect_stream)
        self.btn_disconnect.clicked.connect(self.disconnect_stream)

        display_box = QGroupBox("Display and save")
        dl = QVBoxLayout(display_box)

        gain_row = QHBoxLayout()
        gain_row.addWidget(QLabel("Global gain"))
        self.global_gain = QDoubleSpinBox()
        self.global_gain.setRange(0.1, 1000.0)
        self.global_gain.setValue(1.0)
        self.global_gain.setSingleStep(0.1)
        gain_row.addWidget(self.global_gain)

        self.btn_show_all = QPushButton("Show all")
        self.btn_hide_all = QPushButton("Hide all")
        gain_row.addWidget(self.btn_show_all)
        gain_row.addWidget(self.btn_hide_all)
        dl.addLayout(gain_row)

        self.save_all_check = QCheckBox("Save all channels to file")
        self.save_all_check.setChecked(True)
        dl.addWidget(self.save_all_check)

        grid = QGridLayout()
        grid.addWidget(QLabel("Channel"), 0, 0)
        grid.addWidget(QLabel("Show"), 0, 1)
        grid.addWidget(QLabel("Save"), 0, 2)
        grid.addWidget(QLabel("Gain"), 0, 3)
        for i, ch in enumerate(CHANNEL_NAMES, start=1):
            name_lbl = QLabel(ch)
            show_cb = QCheckBox()
            show_cb.setChecked(True)
            save_cb = QCheckBox()
            save_cb.setChecked(True)
            gain = QDoubleSpinBox()
            gain.setRange(0.1, 1000.0)
            gain.setValue(1.0)
            gain.setSingleStep(0.1)
            self.view_checks[ch] = show_cb
            self.save_checks[ch] = save_cb
            self.gains[ch] = gain
            grid.addWidget(name_lbl, i, 0)
            grid.addWidget(show_cb, i, 1)
            grid.addWidget(save_cb, i, 2)
            grid.addWidget(gain, i, 3)
        dl.addLayout(grid)
        left.addWidget(display_box)

        self.btn_show_all.clicked.connect(lambda: self._set_all_views(True))
        self.btn_hide_all.clicked.connect(lambda: self._set_all_views(False))

        corr_box = QGroupBox("Spearman (2 channels, online)")
        cl = QVBoxLayout(corr_box)
        cl.addWidget(QLabel("Channel 1"))
        self.ch1 = QComboBox(); self.ch1.addItems(CHANNEL_NAMES)
        cl.addWidget(self.ch1)
        cl.addWidget(QLabel("Channel 2"))
        self.ch2 = QComboBox(); self.ch2.addItems(CHANNEL_NAMES); self.ch2.setCurrentIndex(1)
        cl.addWidget(self.ch2)
        cl.addWidget(QLabel("Window (samples)"))
        self.win = QSpinBox(); self.win.setRange(50, 5000); self.win.setValue(500)
        cl.addWidget(self.win)
        cl.addWidget(QLabel("Step (samples)"))
        self.step = QSpinBox(); self.step.setRange(1, 2000); self.step.setValue(50)
        cl.addWidget(self.step)

        sg = QGroupBox("Sound condition")
        sl = QVBoxLayout(sg)
        sl.addWidget(QLabel("Mode"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Threshold  |r| > T", "Range  r in [min, max]"])
        sl.addWidget(self.mode_combo)
        self.invert_check = QCheckBox("Invert condition")
        sl.addWidget(self.invert_check)
        sl.addWidget(QLabel("Threshold T"))
        self.thr = QDoubleSpinBox(); self.thr.setRange(0, 1); self.thr.setValue(0.7); self.thr.setSingleStep(0.05)
        sl.addWidget(self.thr)
        sl.addWidget(QLabel("Range min"))
        self.range_min = QDoubleSpinBox(); self.range_min.setRange(-1, 1); self.range_min.setValue(-0.3); self.range_min.setSingleStep(0.05)
        sl.addWidget(self.range_min)
        sl.addWidget(QLabel("Range max"))
        self.range_max = QDoubleSpinBox(); self.range_max.setRange(-1, 1); self.range_max.setValue(0.8); self.range_max.setSingleStep(0.05)
        sl.addWidget(self.range_max)
        cl.addWidget(sg)

        self.btn_start_corr = QPushButton("Start correlation")
        self.btn_stop_corr = QPushButton("Stop correlation")
        self.btn_test_sound = QPushButton("Test sound")
        self.indicator = QLabel("●")
        self.indicator.setStyleSheet("font-size:24px; color:gray;")
        self.btn_offline = QPushButton("Offline correlations from log")
        cl.addWidget(self.btn_start_corr)
        cl.addWidget(self.btn_stop_corr)
        cl.addWidget(self.btn_test_sound)
        cl.addWidget(self.indicator)
        cl.addWidget(self.btn_offline)
        left.addWidget(corr_box)

        self.btn_start_corr.clicked.connect(self.start_correlation)
        self.btn_stop_corr.clicked.connect(self.stop_correlation)
        self.btn_test_sound.clicked.connect(self.test_sound)
        self.btn_offline.clicked.connect(self.load_offline_file)

        rgb_box = QGroupBox("RGB Spearman (6 channels)")
        rl = QVBoxLayout(rgb_box)
        self.rgb_ch = []
        for i in range(6):
            cb = QComboBox(); cb.addItems(CHANNEL_NAMES)
            if i < N_CH:
                cb.setCurrentIndex(i)
            self.rgb_ch.append(cb)
            rl.addWidget(QLabel(f"Channel {i+1}"))
            rl.addWidget(cb)
        self.btn_rgb_start = QPushButton("Start RGB")
        self.btn_rgb_stop = QPushButton("Stop RGB")
        rl.addWidget(self.btn_rgb_start)
        rl.addWidget(self.btn_rgb_stop)
        self.rgb_bar = QLabel()
        self.rgb_bar.setFixedHeight(25)
        self.rgb_bar.setStyleSheet("background-color:black;")
        rl.addWidget(self.rgb_bar)
        left.addWidget(rgb_box)

        self.btn_rgb_start.clicked.connect(self.start_rgb)
        self.btn_rgb_stop.clicked.connect(self.stop_rgb)

        p300_box = QGroupBox("P300 (LSL markers + offline)")
        pl = QVBoxLayout(p300_box)

        pl.addWidget(QLabel("Marker stream"))
        self.marker_combo = QComboBox()
        pl.addWidget(self.marker_combo)
        marker_row = QHBoxLayout()
        self.btn_refresh_markers = QPushButton("Refresh markers")
        self.btn_connect_marker = QPushButton("Connect marker")
        self.btn_disconnect_marker = QPushButton("Disconnect marker")
        marker_row.addWidget(self.btn_refresh_markers)
        marker_row.addWidget(self.btn_connect_marker)
        marker_row.addWidget(self.btn_disconnect_marker)
        pl.addLayout(marker_row)

        self.marker_info = QLabel("Marker stream: not connected")
        self.marker_info.setWordWrap(True)
        pl.addWidget(self.marker_info)

        self.btn_refresh_markers.clicked.connect(self.refresh_marker_streams)
        self.btn_connect_marker.clicked.connect(self.connect_marker_stream)
        self.btn_disconnect_marker.clicked.connect(self.disconnect_marker_stream)

        labels_row = QGridLayout()
        labels_row.addWidget(QLabel("Target label"), 0, 0)
        self.target_marker = QComboBox(); self.target_marker.setEditable(True); self.target_marker.addItems([DEFAULT_TARGET_MARKER, "1", "target"])
        labels_row.addWidget(self.target_marker, 0, 1)
        labels_row.addWidget(QLabel("NonTarget label"), 1, 0)
        self.nontarget_marker = QComboBox(); self.nontarget_marker.setEditable(True); self.nontarget_marker.addItems([DEFAULT_NONTARGET_MARKER, "2", "nontarget"])
        labels_row.addWidget(self.nontarget_marker, 1, 1)
        pl.addLayout(labels_row)

        params = QGridLayout()
        params.addWidget(QLabel("Epoch start (s)"), 0, 0)
        self.p300_tmin = QDoubleSpinBox(); self.p300_tmin.setRange(-1.0, 0.0); self.p300_tmin.setSingleStep(0.05); self.p300_tmin.setValue(-0.2)
        params.addWidget(self.p300_tmin, 0, 1)
        params.addWidget(QLabel("Epoch end (s)"), 0, 2)
        self.p300_tmax = QDoubleSpinBox(); self.p300_tmax.setRange(0.1, 2.0); self.p300_tmax.setSingleStep(0.05); self.p300_tmax.setValue(0.8)
        params.addWidget(self.p300_tmax, 0, 3)
        params.addWidget(QLabel("Low Hz"), 1, 0)
        self.p300_lfreq = QDoubleSpinBox(); self.p300_lfreq.setRange(0.0, 40.0); self.p300_lfreq.setSingleStep(0.1); self.p300_lfreq.setValue(0.1)
        params.addWidget(self.p300_lfreq, 1, 1)
        params.addWidget(QLabel("High Hz"), 1, 2)
        self.p300_hfreq = QDoubleSpinBox(); self.p300_hfreq.setRange(1.0, 120.0); self.p300_hfreq.setSingleStep(0.5); self.p300_hfreq.setValue(20.0)
        params.addWidget(self.p300_hfreq, 1, 3)
        params.addWidget(QLabel("Reject µV"), 2, 0)
        self.p300_reject = QDoubleSpinBox(); self.p300_reject.setRange(0.0, 1000.0); self.p300_reject.setSingleStep(10.0); self.p300_reject.setValue(150.0)
        params.addWidget(self.p300_reject, 2, 1)
        params.addWidget(QLabel("Min epochs"), 2, 2)
        self.p300_min_epochs = QSpinBox(); self.p300_min_epochs.setRange(4, 500); self.p300_min_epochs.setValue(6)
        params.addWidget(self.p300_min_epochs, 2, 3)
        params.addWidget(QLabel("Display channel"), 3, 0)
        self.p300_channel = QComboBox(); self.p300_channel.addItems(EEG_CHANNEL_NAMES)
        self.p300_channel.setCurrentText("P3-A1")
        params.addWidget(self.p300_channel, 3, 1)
        pl.addLayout(params)

        btns = QHBoxLayout()
        self.btn_p300_start = QPushButton("Start live P300")
        self.btn_p300_stop = QPushButton("Stop live P300")
        btns.addWidget(self.btn_p300_start)
        btns.addWidget(self.btn_p300_stop)
        pl.addLayout(btns)

        btns2 = QHBoxLayout()
        self.btn_p300_view = QPushButton("Open P300 viewer")
        self.btn_p300_stim = QPushButton("Open P300 stimulator")
        self.btn_p300_offline = QPushButton("Offline P300 from logs")
        self.btn_p300_save = QPushButton("Save P300 metrics")
        btns2.addWidget(self.btn_p300_view)
        btns2.addWidget(self.btn_p300_stim)
        btns2.addWidget(self.btn_p300_offline)
        btns2.addWidget(self.btn_p300_save)
        pl.addLayout(btns2)

        self.p300_status = QLabel("P300: idle")
        self.p300_status.setWordWrap(True)
        pl.addWidget(self.p300_status)
        left.addWidget(p300_box)

        self.btn_p300_start.clicked.connect(self.start_p300_live)
        self.btn_p300_stop.clicked.connect(self.stop_p300_live)
        self.btn_p300_view.clicked.connect(self.show_p300_window)
        self.btn_p300_stim.clicked.connect(self.show_p300_stimulator)
        self.btn_p300_offline.clicked.connect(self.load_offline_p300_logs)
        self.btn_p300_save.clicked.connect(self.save_p300_metrics)

        wave_box = QGroupBox("Wave-template correlation")
        wl = QVBoxLayout(wave_box)
        wave_grid = QGridLayout()
        wave_grid.addWidget(QLabel("Template label"), 0, 0)
        self.wavecorr_label = QComboBox(); self.wavecorr_label.setEditable(True); self.wavecorr_label.addItems([DEFAULT_TARGET_MARKER, "1", "target"])
        wave_grid.addWidget(self.wavecorr_label, 0, 1)
        wave_grid.addWidget(QLabel("Channel"), 0, 2)
        self.wavecorr_channel = QComboBox(); self.wavecorr_channel.addItems(EEG_CHANNEL_NAMES)
        self.wavecorr_channel.setCurrentText("P3-A1")
        wave_grid.addWidget(self.wavecorr_channel, 0, 3)
        wave_grid.addWidget(QLabel("Template epochs"), 1, 0)
        self.wavecorr_template_count = QSpinBox(); self.wavecorr_template_count.setRange(2, 100); self.wavecorr_template_count.setValue(8)
        wave_grid.addWidget(self.wavecorr_template_count, 1, 1)
        wl.addLayout(wave_grid)
        wave_btns = QHBoxLayout()
        self.btn_wavecorr_start = QPushButton("Start wave corr")
        self.btn_wavecorr_stop = QPushButton("Stop wave corr")
        self.btn_wavecorr_view = QPushButton("Open wave viewer")
        wave_btns.addWidget(self.btn_wavecorr_start)
        wave_btns.addWidget(self.btn_wavecorr_stop)
        wave_btns.addWidget(self.btn_wavecorr_view)
        wl.addLayout(wave_btns)
        self.wavecorr_status = QLabel("Wave corr: idle")
        self.wavecorr_status.setWordWrap(True)
        wl.addWidget(self.wavecorr_status)
        left.addWidget(wave_box)

        self.btn_wavecorr_start.clicked.connect(self.start_wavecorr_live)
        self.btn_wavecorr_stop.clicked.connect(self.stop_wavecorr_live)
        self.btn_wavecorr_view.clicked.connect(self.show_wavecorr_window)

        left.addStretch()
        left_scroll.setWidget(left_panel)
        main.addWidget(left_scroll)

        self.plot_widget = GraphicsLayoutWidget()
        main.addWidget(self.plot_widget, stretch=1)

    def _setup_timers(self):
        self.draw_timer = QTimer()
        self.draw_timer.timeout.connect(self._gui_tick)
        self.draw_timer.start(1000 // GUI_FPS)

    def _gui_tick(self):
        self._redraw_plots()
        self._process_corr_results()
        self._process_p300_stream()
        self._process_p300_results()
        self._process_wavecorr_results()

    def _set_all_views(self, state):
        for cb in self.view_checks.values():
            cb.setChecked(state)

    def _selected_save_indices(self):
        if self.save_all_check.isChecked():
            return list(range(N_CH))
        idx = [i for i, ch in enumerate(CHANNEL_NAMES) if self.save_checks[ch].isChecked()]
        return idx if idx else list(range(N_CH))

    def _redraw_plots(self):
        if not self.plots:
            return
        with self.disp_lock:
            snapshots = {ch: list(self.disp_buffers[ch]) for ch in CHANNEL_NAMES if ch in self.disp_buffers}
        gg = self.global_gain.value()
        for ch, data_list in snapshots.items():
            plot = self.plots[ch]
            visible = self.view_checks[ch].isChecked()
            plot.setVisible(visible)
            if not visible or not data_list:
                continue
            arr = np.asarray(data_list, dtype=np.float32) * gg * self.gains[ch].value()
            self.curves[ch].setData(arr)

    def _process_corr_results(self):
        last_r = None
        while True:
            try:
                r, _ = self.corr_result_q.get_nowait()
                last_r = r
                if self.corr_window:
                    self.corr_window.add_point(r)
            except queue.Empty:
                break

        if last_r is not None:
            cond = self._check_sound_condition(last_r)
            self.indicator.setStyleSheet(f"font-size:24px; color:{'lime' if cond else 'gray'};")
            self._apply_sound(cond)

    def _process_p300_stream(self):
        new_p300_epoch = False
        while True:
            try:
                label, ts, source = self.marker_queue.get_nowait()
            except queue.Empty:
                break
            if self.marker_log_writer is not None:
                self.marker_log_writer.writerow([f"{ts:.6f}", label, source])
                if self.marker_log_file is not None:
                    self.marker_log_file.flush()
            self.pending_markers.append((label, float(ts), source))

        if not ((self.p300_active or self.wavecorr_active) and self.data_thread):
            return

        times, samples = self.data_thread.get_live_snapshot()
        if times.size == 0 or samples.size == 0:
            return

        target_label = self.target_marker.currentText()
        nontarget_label = self.nontarget_marker.currentText()
        tmin_s = self.p300_tmin.value()
        tmax_s = self.p300_tmax.value()
        remaining = []

        for label, ts, source in self.pending_markers:
            if ts + tmax_s > times[-1]:
                remaining.append((label, ts, source))
                continue
            if ts + tmin_s < times[0]:
                continue

            rel_t, epoch = extract_epoch_from_buffer(times, samples, ts, self.fs, tmin_s, tmax_s)
            if epoch is None:
                continue

            epoch_eeg = epoch[EEG_CHANNEL_INDICES, :]
            is_target = label_matches(label, target_label)
            is_nontarget = label_matches(label, nontarget_label)

            if self.p300_active and (is_target or is_nontarget):
                self.p300_epochs.append(epoch_eeg)
                self.p300_labels.append(1 if is_target else 0)
                if len(self.p300_epochs) > MAX_P300_EPOCHS:
                    self.p300_epochs = self.p300_epochs[-MAX_P300_EPOCHS:]
                    self.p300_labels = self.p300_labels[-MAX_P300_EPOCHS:]
                new_p300_epoch = True

            if self.wavecorr_active:
                self._handle_wavecorr_epoch(label, ts, rel_t, epoch_eeg)

        self.pending_markers = remaining

        if new_p300_epoch:
            self._update_p300_status()
            self._update_p300_result()

    def _start_p300_worker(self):
        self._stop_p300_worker()
        while not self.p300_job_q.empty():
            try:
                self.p300_job_q.get_nowait()
            except queue.Empty:
                break
        while not self.p300_result_q.empty():
            try:
                self.p300_result_q.get_nowait()
            except queue.Empty:
                break
        self.p300_worker = P300Thread(self.p300_job_q, self.p300_result_q)
        self.p300_worker.start()

    def _stop_p300_worker(self):
        if self.p300_worker:
            self.p300_worker.stop()
            self.p300_worker.join(timeout=0.5)
            self.p300_worker = None

    def _queue_p300_job(self):
        if len(self.p300_epochs) < self.p300_min_epochs.value():
            return
        display_name = self.p300_channel.currentText()
        display_idx = EEG_CHANNEL_NAMES.index(display_name) if display_name in EEG_CHANNEL_NAMES else 0
        rel_t = np.linspace(self.p300_tmin.value(), self.p300_tmax.value(), self.p300_epochs[0].shape[-1], dtype=np.float64)
        job = {
            "epochs": np.asarray(self.p300_epochs, dtype=np.float64),
            "labels": np.asarray(self.p300_labels, dtype=np.int32),
            "fs": self.fs,
            "rel_t": rel_t,
            "l_freq": self.p300_lfreq.value(),
            "h_freq": self.p300_hfreq.value(),
            "reject_uv": self.p300_reject.value(),
            "display_idx": display_idx,
            "min_epochs": self.p300_min_epochs.value(),
        }
        try:
            while not self.p300_job_q.empty():
                self.p300_job_q.get_nowait()
        except queue.Empty:
            pass
        try:
            self.p300_job_q.put_nowait(job)
        except queue.Full:
            pass

    def _process_p300_results(self):
        updated = None
        while True:
            try:
                updated = self.p300_result_q.get_nowait()
            except queue.Empty:
                break
        if updated is None:
            return
        self.last_p300_result = updated
        metrics = updated.get("metrics", {})
        self.p300_status.setText(
            f"P300 ready: epochs={metrics.get('n_epochs_total')} | target={metrics.get('n_target')} | "
            f"non-target={metrics.get('n_nontarget')} | bal_acc={metrics.get('balanced_accuracy')} | "
            f"last_score={updated.get('last_trial_score')}"
        )
        if self.p300_window:
            self.p300_window.update_result(updated)

    def refresh_streams(self):
        self.stream_list.clear()
        self.streams = [None]
        self.stream_list.addItem(TEST_STREAM_LABEL)
        for s in resolve_streams():
            self.streams.append(s)
            self.stream_list.addItem(f"{s.name()} | {s.channel_count()} ch | {s.nominal_srate()} Hz")
        self.stream_list.setCurrentRow(0)

    def refresh_marker_streams(self):
        self.marker_combo.clear()
        self.marker_streams = [None]
        self.marker_combo.addItem(TEST_MARKER_LABEL)
        for s in resolve_streams():
            if not stream_looks_like_marker(s):
                continue
            try:
                desc = f"{s.name()} | {s.type()} | {s.channel_count()} ch"
            except Exception:
                desc = f"{s.name()} | {s.channel_count()} ch"
            self.marker_streams.append(s)
            self.marker_combo.addItem(desc)
        self.marker_combo.setCurrentIndex(0)

    def connect_stream(self):
        idx = self.stream_list.currentRow()
        if idx < 0:
            QMessageBox.warning(self, "LSL", "Select a stream first")
            return

        self.disconnect_stream()
        info = self.streams[idx]
        if info is None:
            self.is_test_mode = True
            self.fs = 250
            self.inlet = TestInlet(fs=self.fs, n_ch=N_CH)
            self.stream_info.setText(f"Connected: test mode, {N_CH} channels, {self.fs} Hz")
        else:
            self.is_test_mode = False
            self.inlet = StreamInlet(info, max_buflen=2)
            srate = info.nominal_srate()
            self.fs = int(srate) if srate and srate > 0 else 250
            self.stream_info.setText(
                f"Connected: {info.name()}, {info.channel_count()} channels, {info.nominal_srate()} Hz"
            )

        self._setup_plots()
        self._start_log()
        self._start_data_thread()

    def disconnect_stream(self):
        self.stop_wavecorr_live()
        self.stop_p300_live()
        self.disconnect_marker_stream()
        self.stop_correlation()
        self.stop_rgb()
        self._stop_data_thread()
        self.inlet = None
        self._stop_log()
        self.stream_info.setText("Not connected")

    def connect_marker_stream(self):
        if self.marker_thread is not None:
            self.disconnect_marker_stream()
        idx = self.marker_combo.currentIndex()
        if idx < 0:
            QMessageBox.warning(self, "P300", "Select a marker stream")
            return
        info = self.marker_streams[idx]
        while not self.marker_queue.empty():
            try:
                self.marker_queue.get_nowait()
            except queue.Empty:
                break
        if info is None:
            if not self.is_test_mode or not isinstance(self.inlet, TestInlet):
                QMessageBox.warning(self, "P300", "Internal test markers require EEG test mode.")
                return
            self.marker_thread = TestMarkerThread(self.inlet, self.marker_queue,
                                                  self.target_marker.currentText(),
                                                  self.nontarget_marker.currentText())
            self.marker_thread.start()
            self.marker_info.setText("Marker stream: internal test P300 markers")
            return
        try:
            self.marker_inlet = StreamInlet(info, max_buflen=2)
            self.marker_thread = MarkerThread(self.marker_inlet, self.marker_queue)
            self.marker_thread.start()
            self.marker_info.setText(f"Marker stream: {info.name()} ({info.type()})")
        except Exception as e:
            self.marker_inlet = None
            self.marker_thread = None
            QMessageBox.critical(self, "P300", f"Failed to connect marker stream:\n{e}")

    def disconnect_marker_stream(self):
        self.stop_wavecorr_live()
        if self.marker_thread:
            self.marker_thread.stop()
            self.marker_thread.join(timeout=1.0)
            self.marker_thread = None
        self.marker_inlet = None
        self._stop_marker_log()
        self.marker_info.setText("Marker stream: not connected")

    def _setup_plots(self):
        self.plot_widget.clear()
        self.plots.clear()
        self.curves.clear()
        disp_size = max(int(self.fs * DISPLAY_SEC), 256)
        with self.disp_lock:
            self.disp_buffers.clear()
            for ch in CHANNEL_NAMES:
                self.disp_buffers[ch] = deque(maxlen=disp_size)
        first_plot = None
        for i, ch in enumerate(CHANNEL_NAMES):
            p = self.plot_widget.addPlot(row=i, col=0)
            p.setLabel("left", ch)
            p.setMouseEnabled(x=False, y=False)
            p.hideButtons()
            if first_plot is None:
                first_plot = p
            else:
                p.setXLink(first_plot)
            c = p.plot(pen=pg.mkPen(ch_color(i), width=1))
            self.plots[ch] = p
            self.curves[ch] = c

    def _start_data_thread(self):
        while not self.corr_job_q.empty():
            try:
                self.corr_job_q.get_nowait()
            except queue.Empty:
                break
        self.data_thread = DataThread(
            inlet=self.inlet,
            fs=self.fs,
            log_file=self.log_file,
            log_writer=self.log_writer,
            disp_lock=self.disp_lock,
            disp_buffers=self.disp_buffers,
            corr_job_q=self.corr_job_q,
            save_indices=self._selected_save_indices(),
        )
        self.data_thread.start()

    def _stop_data_thread(self):
        if self.data_thread:
            self.data_thread.stop()
            self.data_thread.join(timeout=1.0)
            self.data_thread = None

    def _start_log(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        mode = "test" if self.is_test_mode else "lsl"
        self.log_filename = f"log_{mode}_{ts}.csv"
        save_indices = self._selected_save_indices()
        header = ["timestamp"] + [CHANNEL_NAMES[i] for i in save_indices]
        self.log_file = open(self.log_filename, "w", newline="", buffering=65536)
        self.log_writer = csv.writer(self.log_file)
        self.log_writer.writerow(header)
        print("Log started:", self.log_filename)

    def _stop_log(self):
        if self.log_file:
            self.log_file.flush()
            self.log_file.close()
            self.log_file = None
            self.log_writer = None
            print("Log stopped")

    def _start_marker_log(self):
        if self.marker_log_file is not None:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        mode = "test" if self.is_test_mode else "lsl"
        self.marker_log_filename = f"markers_{mode}_{ts}.csv"
        self.marker_log_file = open(self.marker_log_filename, "w", newline="", buffering=8192)
        self.marker_log_writer = csv.writer(self.marker_log_file)
        self.marker_log_writer.writerow(["timestamp", "label", "source"])

    def _stop_marker_log(self):
        if self.marker_log_file:
            self.marker_log_file.flush()
            self.marker_log_file.close()
            self.marker_log_file = None
            self.marker_log_writer = None

    def start_correlation(self):
        if not self.inlet or not self.data_thread:
            QMessageBox.warning(self, "LSL", "Not connected!")
            return

        win = self.win.value()
        stp = self.step.value()
        ch1 = self.ch1.currentText()
        ch2 = self.ch2.currentText()
        i1 = CHANNEL_NAMES.index(ch1)
        i2 = CHANNEL_NAMES.index(ch2)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"corr_{ch1}_{ch2}_win{win}_step{stp}_{ts}.csv"
        self.corr_file = open(fname, "w", newline="", buffering=8192)
        self.corr_writer = csv.writer(self.corr_file)
        self.corr_writer.writerow(["timestamp", f"spearman_{ch1}_{ch2}"])

        while not self.corr_job_q.empty():
            try:
                self.corr_job_q.get_nowait()
            except queue.Empty:
                break
        while not self.corr_result_q.empty():
            try:
                self.corr_result_q.get_nowait()
            except queue.Empty:
                break

        if self.corr_thread and self.corr_thread.is_alive():
            self.corr_thread.stop()
            self.corr_thread.join(timeout=0.5)

        self.corr_thread = CorrThread(
            i1=i1, i2=i2,
            job_q=self.corr_job_q,
            result_q=self.corr_result_q,
            corr_file=self.corr_file,
            corr_writer=self.corr_writer,
            lock=self.corr_lock,
        )
        self.corr_thread.start()
        self.data_thread.set_corr(True, win, stp)
        self.corr_active = True

        if self.corr_window is None:
            self.corr_window = CorrelationWindow()
        self.corr_window.reset()
        if self.mode_combo.currentIndex() == 0:
            self.corr_window.set_threshold_lines("abs", self.thr.value())
        else:
            self.corr_window.set_threshold_lines("range", self.range_min.value(), self.range_max.value())
        self.corr_window.show()
        self.corr_window.raise_()
        self.indicator.setStyleSheet("font-size:24px; color:gray;")
        print(f"Correlation started: {ch1} vs {ch2} win={win} step={stp}")

    def stop_correlation(self):
        self.corr_active = False
        if self.data_thread:
            self.data_thread.set_corr(False)
        if self.corr_thread:
            self.corr_thread.stop()
            self.corr_thread.join(timeout=0.5)
            self.corr_thread = None
        self._apply_sound(False)
        with self.corr_lock:
            if self.corr_file:
                self.corr_file.flush()
                self.corr_file.close()
                self.corr_file = None
                self.corr_writer = None
        if self.corr_window:
            self.corr_window.close()
            self.corr_window = None
        self.indicator.setStyleSheet("font-size:24px; color:gray;")

    def _check_sound_condition(self, r):
        mode = self.mode_combo.currentIndex()
        invert = self.invert_check.isChecked()
        cond = (abs(r) > self.thr.value()) if mode == 0 else (self.range_min.value() <= r <= self.range_max.value())
        return (not cond) if invert else cond

    @staticmethod
    def _make_tone_wav(freq=1000, duration_ms=1000, sample_rate=44100):
        import struct
        n = int(sample_rate * duration_ms / 1000)
        pcm = b''
        for i in range(n):
            v = int(0.5 * 32767 * math.sin(2 * math.pi * freq * i / sample_rate))
            pcm += struct.pack('<h', v)
        sz = len(pcm)
        hdr = struct.pack('<4sI4s4sIHHIIHH4sI',
            b'RIFF', 36 + sz, b'WAVE',
            b'fmt ', 16, 1, 1,
            sample_rate, sample_rate * 2, 2, 16,
            b'data', sz)
        return hdr + pcm

    def _apply_sound(self, should_play):
        if winsound is None or self._tone_path is None:
            return
        if should_play and not self.sound_active:
            self.sound_active = True
            winsound.PlaySound(self._tone_path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
        elif not should_play and self.sound_active:
            self.sound_active = False
            winsound.PlaySound(None, winsound.SND_PURGE)

    def test_sound(self):
        if winsound is None or self._tone_path is None:
            QMessageBox.information(self, "Sound", "winsound is available only on Windows.")
            return
        winsound.PlaySound(self._tone_path, winsound.SND_FILENAME | winsound.SND_ASYNC)

    def start_rgb(self):
        if not self.data_thread:
            QMessageBox.warning(self, "LSL", "Not connected!")
            return
        w = self.win.value()
        idx = [CHANNEL_NAMES.index(cb.currentText()) for cb in self.rgb_ch]
        self.data_thread.set_rgb(True, idx, w)
        self.rgb_active = True
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"rgb_win{w}_step{self.step.value()}_{ts}.csv"
        self.rgb_file = open(fname, "w", newline="", buffering=8192)
        self.rgb_writer = csv.writer(self.rgb_file)
        self.rgb_writer.writerow(["tick", "R", "G", "B"])
        self._rgb_tick_cnt = 0
        self._rgb_timer = QTimer()
        self._rgb_timer.timeout.connect(self._compute_rgb_tick)
        self._rgb_timer.start(200)

    def stop_rgb(self):
        self.rgb_active = False
        if self._rgb_timer is not None:
            self._rgb_timer.stop()
            self._rgb_timer = None
        if self.data_thread:
            self.data_thread.set_rgb(False, [], 0)
        if self.rgb_file:
            self.rgb_file.flush()
            self.rgb_file.close()
            self.rgb_file = None
            self.rgb_writer = None
        self.rgb_bar.setStyleSheet("background-color:black;")

    def _compute_rgb_tick(self):
        if not self.data_thread or not self.rgb_active:
            return
        w = self.win.value()
        rings = self.data_thread.rgb_rings
        if any(len(rb) < w for rb in rings):
            return
        rgb_vals = []
        for i in range(0, 6, 2):
            x = np.array(rings[i], dtype=np.float64)[-w:]
            y = np.array(rings[i + 1], dtype=np.float64)[-w:]
            if np.all(x == x[0]) or np.all(y == y[0]):
                rv = 0.0
            else:
                rv, _ = spearmanr(x, y)
                if not np.isfinite(rv):
                    rv = 0.0
            rgb_vals.append(abs(rv))
        R = int(np.clip(rgb_vals[0], 0, 1) * 255)
        G = int(np.clip(rgb_vals[1], 0, 1) * 255)
        B = int(np.clip(rgb_vals[2], 0, 1) * 255)
        self.rgb_bar.setStyleSheet(f"background-color: rgb({R},{G},{B});")
        if self.rgb_writer:
            self.rgb_writer.writerow([self._rgb_tick_cnt, rgb_vals[0], rgb_vals[1], rgb_vals[2]])
        self._rgb_tick_cnt += 1

    def _start_wavecorr_worker(self):
        self._stop_wavecorr_worker()
        while not self.wavecorr_job_q.empty():
            try:
                self.wavecorr_job_q.get_nowait()
            except queue.Empty:
                break
        while not self.wavecorr_result_q.empty():
            try:
                self.wavecorr_result_q.get_nowait()
            except queue.Empty:
                break
        self.wavecorr_worker = WaveCorrThread(self.wavecorr_job_q, self.wavecorr_result_q)
        self.wavecorr_worker.start()

    def _stop_wavecorr_worker(self):
        if self.wavecorr_worker:
            self.wavecorr_worker.stop()
            self.wavecorr_worker.join(timeout=0.5)
            self.wavecorr_worker = None

    def _start_wavecorr_log(self):
        if self.wavecorr_log_file is not None:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.wavecorr_log_filename = f"wavecorr_{ts}.csv"
        self.wavecorr_log_file = open(self.wavecorr_log_filename, "w", newline="", buffering=8192)
        self.wavecorr_log_writer = csv.writer(self.wavecorr_log_file)
        self.wavecorr_log_writer.writerow(["timestamp", "label", "channel", "coef"])

    def _stop_wavecorr_log(self):
        if self.wavecorr_log_file:
            self.wavecorr_log_file.flush()
            self.wavecorr_log_file.close()
            self.wavecorr_log_file = None
            self.wavecorr_log_writer = None

    def _prepare_wavecorr_wave(self, rel_t, epoch_eeg):
        ch_name = self.wavecorr_channel.currentText()
        ch_idx = EEG_CHANNEL_NAMES.index(ch_name) if ch_name in EEG_CHANNEL_NAMES else 0
        wave = np.asarray(epoch_eeg[ch_idx], dtype=np.float64).copy()
        b, a = design_filter(self.fs, self.p300_lfreq.value(), self.p300_hfreq.value())
        if b is not None and a is not None and wave.size > 12:
            try:
                wave = filtfilt(b, a, wave)
            except Exception:
                pass
        base_mask = rel_t < 0
        if np.any(base_mask):
            wave = wave - float(np.mean(wave[base_mask]))
        if self.p300_reject.value() > 0 and np.ptp(wave) > self.p300_reject.value():
            return None
        return wave

    def _handle_wavecorr_epoch(self, label, ts, rel_t, epoch_eeg):
        template_label = self.wavecorr_label.currentText()
        target_label = self.target_marker.currentText()
        nontarget_label = self.nontarget_marker.currentText()
        wave = self._prepare_wavecorr_wave(rel_t, epoch_eeg)
        if wave is None:
            return
        self.wavecorr_rel_t = np.asarray(rel_t, dtype=np.float64)

        if self.wavecorr_template is None and label_matches(label, template_label):
            self.wavecorr_template_epochs.append(wave)
            n_need = self.wavecorr_template_count.value()
            n_now = len(self.wavecorr_template_epochs)
            self.wavecorr_status.setText(
                f"Wave corr: collecting template {n_now}/{n_need} | channel={self.wavecorr_channel.currentText()}"
            )
            if n_now >= n_need:
                self.wavecorr_template = np.mean(np.vstack(self.wavecorr_template_epochs[:n_need]), axis=0)
                self.wavecorr_status.setText(
                    f"Wave corr: template ready | averaged={n_need} | channel={self.wavecorr_channel.currentText()}"
                )
                if self.wavecorr_window:
                    self.wavecorr_window.set_template(self.wavecorr_rel_t, self.wavecorr_template, self.wavecorr_channel.currentText(), n_need)
            return

        if self.wavecorr_template is None:
            return

        if not (label_matches(label, template_label) or label_matches(label, target_label) or label_matches(label, nontarget_label)):
            return

        job = {
            "ts": ts,
            "label": label,
            "wave": wave,
            "template_wave": self.wavecorr_template.copy(),
            "rel_t": self.wavecorr_rel_t.copy(),
            "channel": self.wavecorr_channel.currentText(),
            "template_count": self.wavecorr_template_count.value(),
        }
        try:
            while self.wavecorr_job_q.qsize() > 1:
                self.wavecorr_job_q.get_nowait()
        except Exception:
            pass
        try:
            self.wavecorr_job_q.put_nowait(job)
        except queue.Full:
            pass

    def _process_wavecorr_results(self):
        updated = None
        while True:
            try:
                updated = self.wavecorr_result_q.get_nowait()
            except queue.Empty:
                break
        if updated is None:
            return
        self.last_wavecorr_result = updated
        coef = updated.get("coef")
        label = updated.get("label")
        channel = updated.get("channel")
        self.wavecorr_status.setText(
            f"Wave corr ready: channel={channel} | label={label} | coef={coef} | log={self.wavecorr_log_filename or 'off'}"
        )
        if self.wavecorr_log_writer is not None:
            self.wavecorr_log_writer.writerow([f"{updated.get('ts', time.time()):.6f}", label, channel, coef])
            if self.wavecorr_log_file is not None:
                self.wavecorr_log_file.flush()
        if self.wavecorr_window:
            self.wavecorr_window.add_result(updated)

    def show_wavecorr_window(self):
        if self.wavecorr_window is None:
            self.wavecorr_window = WaveCorrWindow()
        self.wavecorr_window.show()
        self.wavecorr_window.raise_()
        if self.wavecorr_template is not None and self.wavecorr_rel_t is not None:
            self.wavecorr_window.set_template(
                self.wavecorr_rel_t, self.wavecorr_template, self.wavecorr_channel.currentText(), len(self.wavecorr_template_epochs)
            )
        if self.last_wavecorr_result is not None:
            self.wavecorr_window.add_result(self.last_wavecorr_result)

    def start_wavecorr_live(self):
        if not self.data_thread or not self.inlet:
            QMessageBox.warning(self, "Wave corr", "Connect EEG stream first.")
            return
        if self.marker_thread is None:
            if self.is_test_mode and isinstance(self.inlet, TestInlet):
                self.marker_combo.setCurrentIndex(0)
                self.connect_marker_stream()
            else:
                QMessageBox.warning(self, "Wave corr", "Connect marker stream first.")
                return
        self.wavecorr_active = True
        self.wavecorr_template_epochs = []
        self.wavecorr_template = None
        self.wavecorr_rel_t = None
        self.last_wavecorr_result = None
        self._start_marker_log()
        self._start_wavecorr_log()
        self._start_wavecorr_worker()
        self.wavecorr_status.setText(
            f"Wave corr: collecting template 0/{self.wavecorr_template_count.value()} | label={self.wavecorr_label.currentText()}"
        )
        self.show_wavecorr_window()
        if self.wavecorr_window:
            self.wavecorr_window.reset()

    def stop_wavecorr_live(self):
        self.wavecorr_active = False
        if not self.p300_active:
            self._stop_marker_log()
        self._stop_wavecorr_worker()
        self._stop_wavecorr_log()
        self.wavecorr_status.setText("Wave corr: idle")

    def _handle_internal_p300_flash(self, label, tile_idx):
        label = normalize_marker_label(label)
        ts = time.time()
        if self.is_test_mode and isinstance(self.inlet, TestInlet):
            ts = self.inlet.push_marker(label)
        try:
            self.marker_queue.put_nowait((label, float(ts), "stim"))
        except queue.Full:
            pass

    def show_p300_stimulator(self):
        if self.p300_stim_window is None:
            self.p300_stim_window = P300StimulusWindow(flash_callback=self._handle_internal_p300_flash)
        self.p300_stim_window.show()
        self.p300_stim_window.raise_()

    def show_p300_window(self):
        if self.p300_window is None:
            self.p300_window = P300Window()
        self.p300_window.show()
        self.p300_window.raise_()
        if self.last_p300_result is not None:
            self.p300_window.update_result(self.last_p300_result)

    def start_p300_live(self):
        if not self.data_thread or not self.inlet:
            QMessageBox.warning(self, "P300", "Connect EEG stream first.")
            return
        if self.marker_thread is None:
            if self.is_test_mode and isinstance(self.inlet, TestInlet):
                self.marker_combo.setCurrentIndex(0)
                self.connect_marker_stream()
            else:
                QMessageBox.warning(self, "P300", "Connect marker stream first.")
                return
        self.p300_active = True
        self.pending_markers = []
        self.p300_epochs = []
        self.p300_labels = []
        self.last_p300_result = None
        self._start_marker_log()
        while not self.marker_queue.empty():
            try:
                self.marker_queue.get_nowait()
            except queue.Empty:
                break
        self._start_p300_worker()
        self.p300_status.setText("P300: waiting for markers and epochs...")
        self.show_p300_window()
        if self.p300_window:
            self.p300_window.reset()
        if self.is_test_mode:
            self.show_p300_stimulator()

    def stop_p300_live(self):
        self.p300_active = False
        self.pending_markers = []
        if self.p300_stim_window:
            self.p300_stim_window.stop()
        if not self.wavecorr_active:
            self._stop_marker_log()
        self._stop_p300_worker()
        self.p300_status.setText("P300: idle")

    def _update_p300_status(self):
        y = np.asarray(self.p300_labels, dtype=np.int32)
        n_t = int(np.sum(y == 1))
        n_nt = int(np.sum(y == 0))
        self.p300_status.setText(
            f"P300 live: epochs={len(y)} | target={n_t} | non-target={n_nt} | "
            f"marker log={self.marker_log_filename or 'off'}"
        )

    def _update_p300_result(self):
        self._queue_p300_job()

    def save_p300_metrics(self):
        if self.last_p300_result is None:
            QMessageBox.information(self, "P300", "Run live or offline P300 first.")
            return
        fname, _ = QFileDialog.getSaveFileName(self, "Save P300 metrics", "p300_metrics.json", "JSON (*.json)")
        if not fname:
            return
        payload = dict(self.last_p300_result["metrics"])
        payload["target_curve_uV"] = np.asarray(self.last_p300_result["target_curve"]).tolist()
        payload["nontarget_curve_uV"] = np.asarray(self.last_p300_result["nontarget_curve"]).tolist()
        payload["difference_curve_uV"] = np.asarray(self.last_p300_result["diff_curve"]).tolist()
        payload["rel_t_s"] = np.asarray(self.last_p300_result["rel_t"]).tolist()
        with open(fname, "w", encoding="utf-8") as f:
            import json
            json.dump(payload, f, ensure_ascii=False, indent=2)
        QMessageBox.information(self, "P300", f"Saved:\n{fname}")

    def _read_eeg_csv(self, fname):
        with open(fname, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = [row for row in reader if row]
        if len(rows) < 2:
            raise ValueError("Not enough EEG rows")
        arr = np.asarray(rows, dtype=np.float64)
        times = arr[:, 0]
        samples = arr[:, 1:]
        names = header[1:]
        return times, samples, names

    def _read_marker_csv(self, fname):
        markers = []
        with open(fname, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                if not row:
                    continue
                ts = float(row[0])
                label = normalize_marker_label(row[1])
                source = row[2] if len(row) > 2 else "file"
                markers.append((label, ts, source))
        return markers

    def load_offline_p300_logs(self):
        eeg_file, _ = QFileDialog.getOpenFileName(self, "Select EEG log", "", "CSV (*.csv)")
        if not eeg_file:
            return
        marker_file, _ = QFileDialog.getOpenFileName(self, "Select marker log", "", "CSV (*.csv)")
        if not marker_file:
            return
        try:
            times, samples, names = self._read_eeg_csv(eeg_file)
            markers = self._read_marker_csv(marker_file)
            if len(times) < 3:
                raise ValueError("EEG file too short")
            fs = int(round(1.0 / np.median(np.diff(times))))
            tmin_s = self.p300_tmin.value()
            tmax_s = self.p300_tmax.value()
            epochs = []
            labels = []
            target_label = self.target_marker.currentText()
            nontarget_label = self.nontarget_marker.currentText()

            eeg_names = [n for n in names if n != "ECG"]
            eeg_idx = [i for i, n in enumerate(names) if n != "ECG"]
            if not eeg_idx:
                raise ValueError("No EEG channels found in EEG log")

            for label, ts, _ in markers:
                if not (label_matches(label, target_label) or label_matches(label, nontarget_label)):
                    continue
                _, ep = extract_epoch_from_buffer(times, samples, ts, fs, tmin_s, tmax_s)
                if ep is None:
                    continue
                epochs.append(ep[eeg_idx, :])
                labels.append(1 if label_matches(label, target_label) else 0)
            if len(epochs) < self.p300_min_epochs.value():
                raise ValueError("Not enough valid epochs for offline P300")

            display_name = self.p300_channel.currentText()
            display_idx = eeg_names.index(display_name) if display_name in eeg_names else 0
            rel_t = np.linspace(tmin_s, tmax_s, epochs[0].shape[-1], dtype=np.float64)
            result = P300Analyzer.analyze(
                epochs=np.asarray(epochs, dtype=np.float64),
                labels=np.asarray(labels, dtype=np.int32),
                fs=fs,
                rel_t=rel_t,
                l_freq=self.p300_lfreq.value(),
                h_freq=self.p300_hfreq.value(),
                reject_uv=self.p300_reject.value(),
                display_idx=display_idx,
                min_epochs=self.p300_min_epochs.value(),
            )
            if result is None:
                raise ValueError("Need enough clean epochs of both classes for offline P300")
            self.last_p300_result = result
            self.show_p300_window()
            if self.p300_window:
                self.p300_window.update_result(self.last_p300_result)
            metrics = result.get("metrics", {})
            self.p300_status.setText(
                f"Offline P300 ready: epochs={metrics.get('n_epochs_total')} | bal_acc={metrics.get('balanced_accuracy')}"
            )
        except Exception as e:
            QMessageBox.critical(self, "P300", str(e))

    def load_offline_file(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select log file", "", "CSV/Text (*.csv *.txt)")
        if not fname:
            return
        try:
            data = np.loadtxt(fname, delimiter=',', skiprows=1)
        except Exception:
            try:
                data = np.loadtxt(fname, skiprows=1)
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))
                return
        if data.ndim == 1 or data.shape[0] < 2:
            QMessageBox.critical(self, "Error", "Not enough rows.")
            return
        sig = data[:, 1:]
        n_ch = sig.shape[1]
        names = CHANNEL_NAMES[:n_ch]
        w = self.win.value()
        stp = self.step.value()
        out = fname.rsplit('.', 1)[0] + '_offline_corr.csv'
        with open(out, 'w', newline='') as f:
            writer = csv.writer(f)
            hdr = ['window'] + [f"{names[i]}_{names[j]}" for i in range(n_ch) for j in range(i + 1, n_ch)]
            writer.writerow(hdr)
            idx = 0
            row = 0
            while idx + w <= sig.shape[0]:
                vals = []
                for i in range(n_ch):
                    for j in range(i + 1, n_ch):
                        x, y = sig[idx:idx+w, i], sig[idx:idx+w, j]
                        if np.all(x == x[0]) or np.all(y == y[0]):
                            rv = 0.0
                        else:
                            rv, _ = spearmanr(x, y)
                            if not np.isfinite(rv):
                                rv = 0.0
                        vals.append(rv)
                writer.writerow([row] + vals)
                idx += stp
                row += 1
        QMessageBox.information(self, "Done", f"Saved:\n{out}")

    def closeEvent(self, event):
        self.stop_wavecorr_live()
        self.stop_p300_live()
        self.disconnect_marker_stream()
        self.stop_correlation()
        self._stop_data_thread()
        self._stop_log()
        self.stop_rgb()
        try:
            import os
            if self._tone_path:
                os.unlink(self._tone_path)
        except Exception:
            pass
        event.accept()


def main():
    app = QApplication(sys.argv)
    w = EEGViewer()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
