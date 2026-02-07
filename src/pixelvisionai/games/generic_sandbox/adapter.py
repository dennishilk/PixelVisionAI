from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable

import numpy as np

from pixelvisionai.core.engine import GameAdapter
from pixelvisionai.games.generic_sandbox.vision import detect_window_presence


@dataclass
class GameAdapterImpl(GameAdapter):
    name: str = "generic_sandbox"

    def detect_game_state(self, observation: np.ndarray) -> Dict[str, Any]:
        return detect_window_presence(observation)

    def get_available_actions(self, state: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        return []

    def compute_reward(self, prev_state: Dict[str, Any], current_state: Dict[str, Any]) -> float:
        return float(current_state.get("alive", False)) * 0.01

    def is_terminal(self, state: Dict[str, Any]) -> bool:
        return not bool(state.get("alive", True))

    def get_overlay_text(self, state: Dict[str, Any]) -> Iterable[str]:
        return ["Thinking...", f"Window detected: {state.get('alive', False)}"]

    def reset_procedure(self) -> None:
        return None

    def calibration_procedure(self) -> None:
        return None


GenericSandboxAdapter = GameAdapterImpl

__all__ = ["GameAdapterImpl", "GenericSandboxAdapter"]
