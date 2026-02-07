from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Iterable


@dataclass
class Overlay:
    enabled: bool = True

    def render(self, lines: Iterable[str]) -> None:
        if not self.enabled:
            return
        output = "\n".join(lines)
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.write(output + "\n")
        sys.stdout.flush()
