from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

from autopilot_vqa.depth.runner_base import DepthRunnerBase
from autopilot_vqa.utils.logging import get_logger


class DEIMv2Runner(DepthRunnerBase):
    backend = "deimv2"

    def __init__(self, config: Optional[dict[str, Any]] = None):
        self.logger = get_logger()
        cfg = config or {}
        self.model_path = cfg.get("model_path") or os.getenv("AUTOPILOT_VQA_DEIMV2_MODEL_PATH")
        self.device = str(cfg.get("device", os.getenv("AUTOPILOT_VQA_DEIMV2_DEVICE", "cuda")))
        self.dtype = str(cfg.get("dtype", os.getenv("AUTOPILOT_VQA_DEIMV2_DTYPE", "fp16")))

        self._available = False
        self._reason = "DEIMv2 disabled: model not initialized"
        self._model = None
        self._probe_environment()

    def _probe_environment(self) -> None:
        if not self.model_path:
            self._available = False
            self._reason = "DEIMv2 unavailable: model_path is empty"
            return

        if not os.path.isfile(str(self.model_path)):
            self._available = False
            self._reason = f"DEIMv2 unavailable: model_path not found ({self.model_path})"
            return

        try:
            import importlib

            importlib.import_module("torch")
        except Exception:
            self._available = False
            self._reason = "DEIMv2 unavailable: torch import failed"
            return

        # TODO: load DEIMv2 model weights and build inference graph.
        self._available = False
        self._reason = "DEIMv2 placeholder: loader TODO not implemented"

    def is_available(self) -> bool:
        return bool(self._available)

    def get_unavailable_reason(self) -> Optional[str]:
        return self._reason

    def estimate_depth(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        if not self.is_available():
            return None
        if frame_bgr is None:
            return None

        # TODO: replace with real DEIMv2 inference output (HxW float32 depth map).
        h, w = frame_bgr.shape[:2]
        return np.ones((h, w), dtype=np.float32)
