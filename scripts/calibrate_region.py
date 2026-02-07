from __future__ import annotations

from mss import mss


def main() -> None:
    with mss() as sct:
        for idx, monitor in enumerate(sct.monitors):
            print(f"Monitor {idx}: {monitor}")


if __name__ == "__main__":
    main()
