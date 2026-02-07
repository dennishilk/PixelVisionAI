from __future__ import annotations

from typing import Dict


def reward_from_state(prev_state: Dict[str, object], current_state: Dict[str, object]) -> float:
    prev_power = float(prev_state.get("power_balance", 0.0))
    current_power = float(current_state.get("power_balance", 0.0))
    delta = current_power - prev_power
    return delta * 0.1 + float(current_state.get("survival_bonus", 0.01))
