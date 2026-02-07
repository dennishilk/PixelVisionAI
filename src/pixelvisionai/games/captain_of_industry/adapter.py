from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable

import numpy as np

from pixelvisionai.core.engine import GameAdapter
from pixelvisionai.games.captain_of_industry.rewards import reward_from_state
from pixelvisionai.games.captain_of_industry.vision import detect_basic_state


@dataclass
class GameAdapterImpl(GameAdapter):
    name: str = "captain_of_industry"

    def detect_game_state(self, observation: np.ndarray) -> Dict[str, Any]:
        return detect_basic_state(observation)

    def get_available_actions(self, state: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        return [
            {"type": "key", "key": "space", "release": True},
        ]

    def compute_reward(self, prev_state: Dict[str, Any], current_state: Dict[str, Any]) -> float:
        return reward_from_state(prev_state, current_state)

    def is_terminal(self, state: Dict[str, Any]) -> bool:
        return bool(state.get("terminal", False))

    def get_overlay_text(self, state: Dict[str, Any]) -> Iterable[str]:
        return [
            "Thinking...",
            "Goal: stabilize power",
            f"Phase {state.get('phase', 1)}: {state.get('phase_name', 'bootstrap')}",
        ]

    def reset_procedure(self) -> None:
        return None

    def calibration_procedure(self) -> None:
        return None


CaptainOfIndustryAdapter = GameAdapterImpl

__all__ = ["GameAdapterImpl", "CaptainOfIndustryAdapter"]
