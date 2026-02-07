from __future__ import annotations

from typing import Dict, Iterable


def default_actions() -> Iterable[Dict[str, object]]:
    return [
        {"type": "key", "key": "space", "release": True},
    ]
