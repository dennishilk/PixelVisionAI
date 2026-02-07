from __future__ import annotations

import time

from pixelvisionai.core.safety import SafetySystem


def main() -> None:
    safety = SafetySystem(emergency_stop_key="esc", deadman_timeout_s=3.0)
    safety.start()
    print("Press ESC to trigger emergency stop, or wait 3 seconds.")
    while True:
        time.sleep(0.5)
        if safety.check_deadman() or safety.state.emergency_stop_triggered:
            print("Emergency stop triggered.")
            break
    safety.stop()


if __name__ == "__main__":
    main()
