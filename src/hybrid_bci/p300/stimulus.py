import random
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QGridLayout, QLabel, QComboBox, QSpinBox, QPushButton, QHBoxLayout
from PyQt5.QtCore import QTimer, Qt
from hybrid_bci.core.constants import DEFAULT_TARGET_MARKER, DEFAULT_NONTARGET_MARKER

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
        self.stop()
        super().closeEvent(event)



