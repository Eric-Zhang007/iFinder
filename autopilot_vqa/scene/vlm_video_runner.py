import importlib
import json
import os
from typing import Any, Callable, Optional

import numpy as np

from autopilot_vqa.scene.vlm_image_runner import _sanitize_scene_payload


class VideoVLMRunner:
    def __init__(self, plugin: Optional[Callable[[list[np.ndarray], float], Any]] = None):
        self._plugin = plugin or self._load_plugin_from_env()

    def _load_plugin_from_env(self) -> Optional[Callable[[list[np.ndarray], float], Any]]:
        # Prefer AUTOPILOT_VQA_* naming but keep IFINDER_* for backward compatibility.
        spec = (
            os.getenv("AUTOPILOT_VQA_VIDEO_VLM_PLUGIN", "").strip()
            or os.getenv("IFINDER_VIDEO_VLM_PLUGIN", "").strip()
        )
        if not spec:
            return None
        module_name, sep, attr = spec.partition(":")
        if not sep:
            return None
        try:
            module = importlib.import_module(module_name)
            fn = getattr(module, attr)
            return fn if callable(fn) else None
        except Exception:
            return None

    def is_available(self) -> bool:
        return self._plugin is not None

    def infer(self, bgr_frames: list[np.ndarray], fps: float) -> dict:
        if not self.is_available():
            scene = _sanitize_scene_payload({}, "Runner unavailable")
            return {"event_description": scene["event_description"]}

        raw: Any
        try:
            raw = self._plugin(bgr_frames, float(fps))
        except Exception:
            scene = _sanitize_scene_payload({}, "Plugin execution failed")
            return {"event_description": scene["event_description"]}

        # Support direct event JSON or wrapped scene JSON.
        obj = raw
        if isinstance(raw, str):
            try:
                obj = json.loads(raw)
            except Exception:
                obj = {}

        if isinstance(obj, dict) and "event_description" not in obj:
            obj = {"event_description": obj}

        scene = _sanitize_scene_payload(obj if isinstance(obj, dict) else {}, "Invalid plugin response")
        return {"event_description": scene["event_description"]}
