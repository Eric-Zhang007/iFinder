from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class DepthRunnerBase(ABC):
    backend: str = "none"

    @abstractmethod
    def is_available(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def estimate_depth(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        raise NotImplementedError

    def estimate_depth_batch(self, frames_bgr: list[np.ndarray]) -> list[np.ndarray | None]:
        return [self.estimate_depth(frame) for frame in frames_bgr]

    def get_unavailable_reason(self) -> Optional[str]:
        return None
