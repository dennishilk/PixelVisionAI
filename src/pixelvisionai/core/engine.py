from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np

from pixelvisionai.core.config import EngineConfig
from pixelvisionai.core.input import InputController
from pixelvisionai.core.logging import Logger
from pixelvisionai.core.overlay import Overlay
from pixelvisionai.core.safety import SafetySystem
from pixelvisionai.core.vision import FrameStack, FrameTimer, VisionPipeline


class GameAdapter(abc.ABC):
    name: str

    @abc.abstractmethod
    def detect_game_state(self, observation: np.ndarray) -> Dict[str, Any]:
        raise NotImplementedError

    @abc.abstractmethod
    def get_available_actions(self, state: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        raise NotImplementedError

    @abc.abstractmethod
    def compute_reward(self, prev_state: Dict[str, Any], current_state: Dict[str, Any]) -> float:
        raise NotImplementedError

    @abc.abstractmethod
    def is_terminal(self, state: Dict[str, Any]) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    def get_overlay_text(self, state: Dict[str, Any]) -> Iterable[str]:
        raise NotImplementedError

    @abc.abstractmethod
    def reset_procedure(self) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def calibration_procedure(self) -> None:
        raise NotImplementedError


@dataclass
class EngineState:
    step: int = 0
    last_reward: float = 0.0


class CoreEngine:
    def __init__(self, adapter: GameAdapter, config: EngineConfig) -> None:
        self.adapter = adapter
        self.config = config
        self.vision = VisionPipeline(
            width=config.core.frame_width,
            height=config.core.frame_height,
        )
        self.frame_stack = FrameStack.create(config.core.stack_size)
        self.input_controller = InputController()
        self.overlay = Overlay(enabled=config.core.overlay_enabled)
        self.logger = Logger(log_dir=config.core.log_dir)
        self.safety = SafetySystem(
            emergency_stop_key=config.core.emergency_stop_key,
            deadman_timeout_s=config.core.deadman_timeout_s,
        )
        self.timer = FrameTimer(config.core.capture_fps)
        self.state = EngineState()

    def run(self, max_steps: Optional[int] = None) -> None:
        self.adapter.reset_procedure()
        self.safety.start()
        prev_state: Dict[str, Any] | None = None
        while True:
            self.timer.sync()
            observation = self.vision.capture_preprocessed()
            stacked = self.frame_stack.push(observation)
            state = self.adapter.detect_game_state(stacked)
            actions = list(self.adapter.get_available_actions(state))
            reward = self.adapter.compute_reward(prev_state or state, state)
            self.state.last_reward = reward
            self.logger.log({"step": self.state.step, "reward": reward, "state": state})
            self.overlay.render(self.adapter.get_overlay_text(state))
            self.state.step += 1
            if self.adapter.is_terminal(state):
                break
            if self.safety.check_deadman() or self.safety.state.emergency_stop_triggered:
                break
            if actions:
                self.step_action(actions[0])
            prev_state = state
            if max_steps is not None and self.state.step >= max_steps:
                break
        self.safety.stop()

    def step_action(self, action: Dict[str, Any]) -> None:
        if action.get("type") == "mouse":
            self.input_controller.click_mouse(action["position"], action.get("button", "left"))
        if action.get("type") == "key":
            self.input_controller.press_key(action["key"])
            if action.get("release", True):
                self.input_controller.release_key(action["key"])
        self.safety.update_action_time()
