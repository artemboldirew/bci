import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel
from PyQt5.QtCore import Qt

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



