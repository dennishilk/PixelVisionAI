from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

from pynput import keyboard


@dataclass
class SafetyState:
    emergency_stop_triggered: bool = False
    last_action_time: float = 0.0


class SafetySystem:
    def __init__(
        self,
        emergency_stop_key: str = "esc",
        deadman_timeout_s: float = 5.0,
    ) -> None:
        self.state = SafetyState(last_action_time=time.time())
        self._emergency_stop_key = emergency_stop_key
        self._deadman_timeout_s = deadman_timeout_s
        self._listener: keyboard.Listener | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        def on_press(key):
            if key == keyboard.Key.esc or getattr(key, "name", None) == self._emergency_stop_key:
                with self._lock:
                    self.state.emergency_stop_triggered = True

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.start()

    def stop(self) -> None:
        if self._listener:
            self._listener.stop()

    def update_action_time(self) -> None:
        with self._lock:
            self.state.last_action_time = time.time()

    def check_deadman(self) -> bool:
        with self._lock:
            if time.time() - self.state.last_action_time > self._deadman_timeout_s:
                self.state.emergency_stop_triggered = True
        return self.state.emergency_stop_triggered

    def run_guard_loop(self, on_trigger: Callable[[], None]) -> None:
        while True:
            if self.check_deadman() or self.state.emergency_stop_triggered:
                on_trigger()
                break
            time.sleep(0.1)
