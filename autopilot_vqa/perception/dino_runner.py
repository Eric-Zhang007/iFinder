from __future__ import annotations

import os
from typing import Any, Callable, Optional

from autopilot_vqa.perception.runner_base import PerceptionRunnerBase
from autopilot_vqa.perception.types import LaneFrameOutput, RunnerInput, RunnerOutput
from autopilot_vqa.utils.logging import get_logger


class DinoPerceptionRunner(PerceptionRunnerBase):
    """Skeleton for future real perception stack.

    TODO:
    - Integrate DINOv3 feature extractor.
    - Add detection head and category logits.
    - Add ReID association for temporal track linking.
    - Add depth/distance head and yaw head.
    - Add lane segmentation/line extraction head.
    """

    name = "dino"

    def __init__(self, config: Optional[dict[str, Any]] = None):
        cfg = config or {}
        self.logger = get_logger()
        self.model_path = cfg.get("model_path") or os.getenv("AUTOPILOT_VQA_DINO_MODEL_PATH")
        self.device = str(cfg.get("device", os.getenv("AUTOPILOT_VQA_DINO_DEVICE", "cuda")))
        self.dtype = str(cfg.get("dtype", os.getenv("AUTOPILOT_VQA_DINO_DTYPE", "fp16")))
        self.allow_fallback_to_dummy = bool(cfg.get("allow_fallback_to_dummy", True))
        self._available = False
        self._reason: Optional[str] = None
        self._probe_runtime()

    def _probe_runtime(self) -> None:
        if not self.model_path:
            self._available = False
            self._reason = "DINO unavailable: model_path is empty"
            return
        if not os.path.isfile(str(self.model_path)):
            self._available = False
            self._reason = f"DINO unavailable: model_path not found ({self.model_path})"
            return
        try:
            import importlib

            importlib.import_module("torch")
        except Exception:
            self._available = False
            self._reason = "DINO unavailable: torch import failed"
            return
        self._available = True
        self._reason = None

    def is_available(self) -> bool:
        return bool(self._available)

    def get_unavailable_reason(self) -> Optional[str]:
        return self._reason

    def warmup(self) -> None:
        # TODO: initialize DINOv3 feature extractor and lightweight heads.
        return

    def infer_on_frames(
        self,
        frame_indices: list[int],
        frame_getter: Callable[[int], Optional[Any]],
    ) -> dict[str, Any]:
        # Touch frames so integration path can be validated end-to-end.
        for frame_idx in frame_indices[: min(2, len(frame_indices))]:
            _ = frame_getter(frame_idx)
        # TODO: integrate real DINOv3 outputs and convert to RunnerOutput-compatible payload.
        return {
            "tracks": [],
            "lane_frames": [],
            "module_signals": {
                "detection": {"runner": self.name, "status": "todo"},
                "tracking": {"runner": self.name, "status": "todo"},
                "depth": {"runner": self.name, "status": "todo"},
                "lane": {"runner": self.name, "status": "todo"},
            },
        }

    def run(
        self,
        runner_input: RunnerInput,
        frame_loader: Callable[[int], Optional[Any]],
        config: dict[str, Any],
        stage1_context: Optional[dict[str, Any]] = None,
    ) -> RunnerOutput:
        _ = (config, stage1_context)
        payload = self.infer_on_frames(runner_input.frame_indices, frame_loader)
        lane_frames_raw = payload.get("lane_frames", [])
        lane_frames: list[LaneFrameOutput] = []
        for lf in lane_frames_raw:
            if isinstance(lf, LaneFrameOutput):
                lane_frames.append(lf)
        return RunnerOutput(
            tracks=payload.get("tracks", []),
            lane_frames=lane_frames,
            module_signals=payload.get("module_signals", {}),
        )
