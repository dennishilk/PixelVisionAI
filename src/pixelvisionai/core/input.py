from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from pynput import keyboard, mouse


@dataclass
class MouseAction:
    position: Tuple[int, int]
    button: str = "left"
    click: bool = True


@dataclass
class KeyAction:
    key: str
    press: bool = True


class InputController:
    def __init__(self) -> None:
        self._mouse = mouse.Controller()
        self._keyboard = keyboard.Controller()

    def move_mouse(self, position: Tuple[int, int]) -> None:
        self._mouse.position = position

    def click_mouse(self, position: Tuple[int, int], button: str = "left") -> None:
        self._mouse.position = position
        btn = mouse.Button.left if button == "left" else mouse.Button.right
        self._mouse.click(btn)

    def press_key(self, key: str) -> None:
        self._keyboard.press(self._normalize_key(key))

    def release_key(self, key: str) -> None:
        self._keyboard.release(self._normalize_key(key))

    def _normalize_key(self, key: str):
        if len(key) == 1:
            return key
        return getattr(keyboard.Key, key)
