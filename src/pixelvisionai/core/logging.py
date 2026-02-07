from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class Logger:
    log_dir: str

    def __post_init__(self) -> None:
        os.makedirs(self.log_dir, exist_ok=True)

    def log(self, data: Dict[str, Any]) -> None:
        timestamp = time.time()
        path = os.path.join(self.log_dir, f"step_{int(timestamp * 1000)}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"timestamp": timestamp, **data}, handle, indent=2)
