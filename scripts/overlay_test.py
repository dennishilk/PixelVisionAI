from __future__ import annotations

import time

from pixelvisionai.core.overlay import Overlay


def main() -> None:
    overlay = Overlay(enabled=True)
    for i in range(3):
        overlay.render(["Overlay test", f"tick: {i}"])
        time.sleep(0.5)


if __name__ == "__main__":
    main()
