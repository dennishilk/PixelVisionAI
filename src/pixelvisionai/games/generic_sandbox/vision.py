from __future__ import annotations

from typing import Any, Dict

import numpy as np


def detect_window_presence(observation: np.ndarray) -> Dict[str, Any]:
    alive = bool(np.mean(observation) > 0)
    return {"alive": alive}
