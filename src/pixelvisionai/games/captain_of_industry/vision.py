from __future__ import annotations

from typing import Any, Dict

import numpy as np


def detect_basic_state(observation: np.ndarray) -> Dict[str, Any]:
    mean_intensity = float(np.mean(observation))
    phase = 1 if mean_intensity < 80 else 2
    phase_name = "bootstrap" if phase == 1 else "iron production"
    return {
        "mean_intensity": mean_intensity,
        "phase": phase,
        "phase_name": phase_name,
        "power_balance": mean_intensity / 255.0,
        "survival_bonus": 0.01,
        "terminal": False,
    }
