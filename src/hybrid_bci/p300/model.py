import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_p300_classifier():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])


def train_p300_classifier(epochs, labels, test_size=0.25, random_state=42):
    y = np.asarray(labels, dtype=np.int32)
    x2 = np.asarray(epochs, dtype=np.float64).reshape(len(y), -1)
    clf = build_p300_classifier()
    unique, counts = np.unique(y, return_counts=True)
    count_map = {int(k): int(v) for k, v in zip(unique, counts)}
    n_target, n_nontarget = count_map.get(1, 0), count_map.get(0, 0)
    min_class = min(n_target, n_nontarget) if count_map else 0
    metrics = {"n_epochs_total": int(len(y)), "n_target": int(n_target), "n_nontarget": int(n_nontarget), "accuracy": None, "balanced_accuracy": None, "roc_auc": None, "confusion_matrix": [[0, 0], [0, 0]], "cv_balanced_accuracy_mean": None, "cv_balanced_accuracy_std": None}
    if len(unique) < 2 or min_class < 2 or len(y) < 6:
        clf.fit(x2, y)
        return clf, metrics, np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    x_train, x_test, y_train, y_test = train_test_split(x2, y, test_size=min(max(test_size, 0.1), 0.5), random_state=random_state, stratify=y)
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)
    metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
    metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_test, y_pred))
    metrics["confusion_matrix"] = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
    try:
        y_score = clf.predict_proba(x_test)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(x_test)
        metrics["roc_auc"] = float(roc_auc_score(y_test, y_score))
    except Exception:
        pass
    try:
        n_splits = min(5, min_class)
        if n_splits >= 2:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            cv_scores = cross_val_score(clf, x2, y, cv=cv, scoring="balanced_accuracy")
            metrics["cv_balanced_accuracy_mean"] = float(np.mean(cv_scores))
            metrics["cv_balanced_accuracy_std"] = float(np.std(cv_scores))
    except Exception:
        pass
    return clf, metrics, y_test, y_pred


def predict_p300_scores(model, epochs):
    x2 = np.asarray(epochs, dtype=np.float64).reshape(epochs.shape[0], -1)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x2), dtype=np.float64)
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x2)[:, 1], dtype=np.float64)
    return np.asarray(model.predict(x2), dtype=np.float64)
