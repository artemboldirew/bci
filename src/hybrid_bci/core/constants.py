"""Core constants for EEG/BCI app."""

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
DEFAULT_TARGET_MARKER = "Target"
DEFAULT_NONTARGET_MARKER = "NonTarget"
