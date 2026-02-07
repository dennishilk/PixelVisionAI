from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict

import yaml


@dataclass
class CoreConfig:
    capture_fps: int = 10
    stack_size: int = 4
    overlay_enabled: bool = True
    log_dir: str = "logs"
    emergency_stop_key: str = "esc"
    deadman_timeout_s: float = 5.0
    frame_width: int = 320
    frame_height: int = 180


@dataclass
class EngineConfig:
    core: CoreConfig = field(default_factory=CoreConfig)
    game: Dict[str, Any] = field(default_factory=dict)


def load_config(path: str) -> EngineConfig:
    if not os.path.exists(path):
        return EngineConfig()
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    core_data = data.get("core", {})
    core_config = CoreConfig(**{k: v for k, v in core_data.items() if hasattr(CoreConfig, k)})
    game_config = data.get("game", {})
    return EngineConfig(core=core_config, game=game_config)
