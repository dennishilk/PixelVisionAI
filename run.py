from __future__ import annotations

import argparse
from typing import Dict

from pixelvisionai.core.config import EngineConfig, load_config
from pixelvisionai.core.engine import CoreEngine
from pixelvisionai.games.captain_of_industry.adapter import CaptainOfIndustryAdapter
from pixelvisionai.games.generic_sandbox.adapter import GenericSandboxAdapter


ADAPTERS: Dict[str, type] = {
    "captain_of_industry": CaptainOfIndustryAdapter,
    "generic_sandbox": GenericSandboxAdapter,
}

CONFIGS: Dict[str, str] = {
    "captain_of_industry": "configs/captain_of_industry.yaml",
    "generic_sandbox": "configs/generic.yaml",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="PixelVisionAI runner")
    parser.add_argument("--game", required=True, choices=ADAPTERS.keys())
    parser.add_argument("--config", default=None)
    parser.add_argument("--max-steps", type=int, default=100)
    args = parser.parse_args()

    config_path = args.config or CONFIGS[args.game]
    config = load_config(config_path)
    adapter = ADAPTERS[args.game]()
    engine = CoreEngine(adapter=adapter, config=config)
    engine.run(max_steps=args.max_steps)


if __name__ == "__main__":
    main()
