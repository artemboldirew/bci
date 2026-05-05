from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class P300Result:
    rel_t: Any
    target_curve: Any
    nontarget_curve: Any
    diff_curve: Any
    metrics: Dict[str, Any]
    last_trial_score: Optional[float]
    last_trial_label: int
