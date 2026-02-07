from __future__ import annotations

from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np

from pixelvisionai.core.engine import CoreEngine, GameAdapter
from pixelvisionai.core.vision import FrameStack


class PixelVisionEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, engine: CoreEngine, adapter: GameAdapter):
        super().__init__()
        self.engine = engine
        self.adapter = adapter
        self.frame_stack = FrameStack.create(self.engine.config.core.stack_size)
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(self.engine.config.core.stack_size, self.engine.config.core.frame_height, self.engine.config.core.frame_width),
            dtype=np.uint8,
        )
        self.action_space = gym.spaces.Discrete(1)

    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self.adapter.reset_procedure()
        frame = self.engine.vision.capture_preprocessed()
        stacked = self.frame_stack.push(frame)
        state = self.adapter.detect_game_state(stacked)
        return stacked, state

    def step(self, action: int):
        _ = action
        frame = self.engine.vision.capture_preprocessed()
        stacked = self.frame_stack.push(frame)
        state = self.adapter.detect_game_state(stacked)
        reward = self.adapter.compute_reward(state, state)
        terminated = self.adapter.is_terminal(state)
        return stacked, reward, terminated, False, state

    def render(self):
        return None
