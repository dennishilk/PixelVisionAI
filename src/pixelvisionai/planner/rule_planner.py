from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

from pixelvisionai.core.engine import GameAdapter


@dataclass
class RulePlanner:
    adapter: GameAdapter

    def select_action(self, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        actions = list(self.adapter.get_available_actions(state))
        return actions[0] if actions else None

    def explain(self, state: Dict[str, Any]) -> Iterable[str]:
        return ["Thinking...", f"State keys: {list(state.keys())}"]
