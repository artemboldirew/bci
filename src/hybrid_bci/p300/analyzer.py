import numpy as np
from hybrid_bci.signal.epochs import prepare_p300_epochs
from .model import train_p300_classifier, predict_p300_scores


def analyze_p300(epochs, labels, fs, rel_t, l_freq, h_freq, reject_uv, display_idx=0, min_epochs=12):
    epochs = np.asarray(epochs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    if epochs.ndim != 3 or epochs.shape[0] < min_epochs:
        return None
    prepared, keep = prepare_p300_epochs(epochs, fs, rel_t, l_freq, h_freq, reject_uv)
    if prepared.size == 0:
        return None
    labels = labels[keep]
    if prepared.shape[0] < min_epochs or len(np.unique(labels)) < 2:
        return None
    display_idx = int(np.clip(display_idx, 0, prepared.shape[1] - 1))
    target_curve = prepared[labels == 1, display_idx, :].mean(axis=0)
    nontarget_curve = prepared[labels == 0, display_idx, :].mean(axis=0)
    clf, metrics, _, _ = train_p300_classifier(prepared, labels)
    last_score = None
    try:
        scores = predict_p300_scores(clf, prepared)
        if scores.size:
            last_score = float(scores[-1])
    except Exception:
        pass
    return {"rel_t": np.asarray(rel_t, dtype=np.float64), "target_curve": np.asarray(target_curve, dtype=np.float64), "nontarget_curve": np.asarray(nontarget_curve, dtype=np.float64), "diff_curve": np.asarray(target_curve - nontarget_curve, dtype=np.float64), "metrics": metrics, "last_trial_score": last_score, "last_trial_label": int(labels[-1])}


class P300Analyzer:
    analyze = staticmethod(analyze_p300)
