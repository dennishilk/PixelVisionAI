from __future__ import annotations

from typing import Any

from pixelvisionai.core.engine import CoreEngine, GameAdapter
from pixelvisionai.rl.env import PixelVisionEnv


def train(adapter: GameAdapter, engine: CoreEngine, steps: int = 10) -> None:
    env = PixelVisionEnv(engine, adapter)
    observation, info = env.reset()
    for _ in range(steps):
        observation, reward, terminated, _, info = env.step(0)
        if terminated:
            break
