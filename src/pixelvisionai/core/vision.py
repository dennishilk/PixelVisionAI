from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import cv2
import numpy as np
from mss import mss


@dataclass
class FrameStack:
    stack_size: int
    frames: Deque[np.ndarray]

    @classmethod
    def create(cls, stack_size: int) -> "FrameStack":
        return cls(stack_size=stack_size, frames=deque(maxlen=stack_size))

    def push(self, frame: np.ndarray) -> np.ndarray:
        self.frames.append(frame)
        return self.get()

    def get(self) -> np.ndarray:
        if not self.frames:
            return np.zeros((self.stack_size, 1, 1), dtype=np.uint8)
        while len(self.frames) < self.stack_size:
            self.frames.append(self.frames[-1])
        return np.stack(list(self.frames), axis=0)


@dataclass
class VisionPipeline:
    width: int
    height: int
    monitor_index: int = 1

    def __post_init__(self) -> None:
        self._sct = mss()

    def capture(self) -> np.ndarray:
        monitor = self._sct.monitors[self.monitor_index]
        raw = np.array(self._sct.grab(monitor))
        frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        return frame

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        resized = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        return gray

    def capture_preprocessed(self) -> np.ndarray:
        frame = self.capture()
        return self.preprocess(frame)


class FrameTimer:
    def __init__(self, fps: int) -> None:
        self.delay = 1.0 / max(1, fps)
        self._last_time = time.time()

    def sync(self) -> None:
        elapsed = time.time() - self._last_time
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)
        self._last_time = time.time()
