from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional

import numpy as np

from pixelvisionai.core.engine import GameAdapter
from pixelvisionai.games.captain_of_industry.rewards import reward_from_state
from pixelvisionai.games.captain_of_industry.vision import detect_basic_state


@dataclass
class MacroStats:
    score: float
    last_reward: float = 0.0
    times_used: int = 0


@dataclass
class MacroPlan:
    name: str
    actions: Deque[Optional[Dict[str, Any]]]


@dataclass
class GameAdapterImpl(GameAdapter):
    name: str = "captain_of_industry"
    tutorial_weight: float = 1.0
    tutorial_decay: float = 0.08
    learning_rate: float = 0.25
    exploration_start: float = 0.35
    exploration_min: float = 0.05
    exploration_decay: float = 0.82
    macro_stats: Dict[str, MacroStats] = field(default_factory=dict)
    tutorial_biases: Dict[str, float] = field(default_factory=dict)
    active_macro: Optional[str] = None
    macro_plan: Optional[MacroPlan] = None
    macro_reward_total: float = 0.0
    pending_macro_finalize: bool = False
    macro_count: int = 0
    last_reward: float = 0.0
    start_time: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self.tutorial_biases = {
            "open_build_menu": 0.25,
            "place_basic_building": 0.35,
            "connect_conveyor": 0.2,
            "adjust_camera": 0.1,
            "wait_and_observe": 0.1,
        }
        self.macro_stats = {
            name: MacroStats(score=0.0) for name in self.tutorial_biases
        }

    def detect_game_state(self, observation: np.ndarray) -> Dict[str, Any]:
        state = detect_basic_state(observation)
        state["frame_shape"] = observation.shape
        return state

    def get_available_actions(self, state: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        if self.pending_macro_finalize:
            return []

        if self.macro_plan is None or not self.macro_plan.actions:
            self.active_macro = self.select_macro()
            self.macro_plan = self.build_macro_plan(self.active_macro, state)
            self.macro_reward_total = 0.0

        if not self.macro_plan.actions:
            self.pending_macro_finalize = True
            return []

        action = self.macro_plan.actions.popleft()
        if not self.macro_plan.actions:
            self.pending_macro_finalize = True
        return [action] if action is not None else []

    def compute_reward(self, prev_state: Dict[str, Any], current_state: Dict[str, Any]) -> float:
        reward = reward_from_state(prev_state, current_state)
        self.last_reward = reward
        if self.active_macro:
            self.macro_reward_total += reward
        if self.pending_macro_finalize and self.active_macro:
            self.finalize_macro()
        return reward

    def is_terminal(self, state: Dict[str, Any]) -> bool:
        return bool(state.get("terminal", False))

    def get_overlay_text(self, state: Dict[str, Any]) -> Iterable[str]:
        runtime_minutes = (time.monotonic() - self.start_time) / 60.0
        best_macro = self.best_macro()
        current_score = (
            self.combined_score(self.active_macro) if self.active_macro else 0.0
        )
        macro_last_reward = (
            self.macro_stats[self.active_macro].last_reward
            if self.active_macro in self.macro_stats
            else 0.0
        )
        learning_mode = "tutorial-biased" if self.tutorial_weight > 0.3 else "learned"
        return [
            "PixelVisionAI",
            "Game: Captain of Industry",
            f"Current macro: {self.active_macro or 'idle'}",
            f"Macro preference score: {current_score:.3f}",
            f"Macro last reward: {macro_last_reward:.4f}",
            f"Best macro so far: {best_macro}",
            f"Learning mode: {learning_mode}",
            f"Last reward: {self.last_reward:.4f}",
            f"Runtime: {runtime_minutes:.1f} min",
        ]

    def reset_procedure(self) -> None:
        return None

    def calibration_procedure(self) -> None:
        return None

    def select_macro(self) -> str:
        exploration = max(
            self.exploration_min,
            self.exploration_start * (self.exploration_decay ** max(self.macro_count, 0)),
        )
        macro_names = list(self.macro_stats.keys())
        if random.random() < exploration:
            return random.choice(macro_names)
        scores = [self.combined_score(name) for name in macro_names]
        return macro_names[int(np.argmax(scores))]

    def combined_score(self, name: str) -> float:
        learned_score = self.macro_stats[name].score
        tutorial_score = self.tutorial_biases.get(name, 0.0)
        return (self.tutorial_weight * tutorial_score) + (
            (1.0 - self.tutorial_weight) * learned_score
        )

    def build_macro_plan(self, name: str, state: Dict[str, Any]) -> MacroPlan:
        frame_shape = state.get("frame_shape", (1, 1, 1))
        height = int(frame_shape[-2]) if len(frame_shape) >= 2 else 1
        width = int(frame_shape[-1]) if len(frame_shape) >= 1 else 1
        center = (max(0, width // 2), max(0, height // 2))
        offset = (max(0, width // 2 + 40), max(0, height // 2 + 40))

        plans: Dict[str, List[Optional[Dict[str, Any]]]] = {
            "open_build_menu": [
                {"type": "key", "key": "b", "release": True},
                None,
                {"type": "key", "key": "esc", "release": True},
            ],
            "place_basic_building": [
                {"type": "key", "key": "b", "release": True},
                {"type": "mouse", "position": center, "button": "left"},
                {"type": "key", "key": "esc", "release": True},
            ],
            "connect_conveyor": [
                {"type": "key", "key": "c", "release": True},
                {"type": "mouse", "position": center, "button": "left"},
                {"type": "mouse", "position": offset, "button": "left"},
                {"type": "key", "key": "esc", "release": True},
            ],
            "adjust_camera": [
                {"type": "key", "key": "w", "release": True},
                {"type": "key", "key": "a", "release": True},
                {"type": "key", "key": "s", "release": True},
                {"type": "key", "key": "d", "release": True},
            ],
            "wait_and_observe": [None, None, None],
        }
        actions = plans.get(name, [None])
        return MacroPlan(name=name, actions=deque(actions))

    def finalize_macro(self) -> None:
        stats = self.macro_stats[self.active_macro]
        stats.times_used += 1
        stats.last_reward = self.macro_reward_total
        stats.score += self.learning_rate * (self.macro_reward_total - stats.score)
        self.macro_count += 1
        self.tutorial_weight = max(0.0, self.tutorial_weight - self.tutorial_decay)
        self.pending_macro_finalize = False
        self.active_macro = None
        self.macro_plan = None
        self.macro_reward_total = 0.0

    def best_macro(self) -> str:
        best_name = max(self.macro_stats, key=lambda name: self.macro_stats[name].score)
        best_score = self.macro_stats[best_name].score
        return f"{best_name} ({best_score:.2f})"


CaptainOfIndustryAdapter = GameAdapterImpl

__all__ = ["GameAdapterImpl", "CaptainOfIndustryAdapter"]
