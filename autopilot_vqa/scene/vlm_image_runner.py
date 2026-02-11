import importlib
import json
import os
from typing import Any, Callable, Optional

import numpy as np

from autopilot_vqa.scene.prompts import SCENE_JSON_PROMPT


_STATIC_CONTEXT_CANDIDATES = {
    "weather": {"clear", "rain", "snow", "fog", "overcast", "unknown"},
    "lighting": {"daytime", "night", "dusk_dawn", "tunnel", "unknown"},
    "time_of_day": {"morning", "noon", "afternoon", "evening", "night", "unknown"},
    "road_type": {"highway", "urban", "rural", "intersection", "parking_lot", "unknown"},
    "visibility": {"good", "moderate", "poor", "unknown"},
}

_EVENT_SUMMARY_CANDIDATES = {
    "normal_driving",
    "turning",
    "lane_change",
    "braking",
    "stopped",
    "obstacle_avoidance",
    "intersection_crossing",
    "unknown",
}

_KEY_ENTITY_CANDIDATES = {
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_light",
    "stop_sign",
    "lane_marking",
    "crosswalk",
    "unknown",
}


def _coerce_conf(v: Any) -> float:
    try:
        c = float(v)
    except Exception:
        c = 0.0
    return max(0.0, min(1.0, c))


def _as_dict(payload: Any) -> dict:
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        try:
            data = json.loads(payload)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def _sanitize_value(value: Any, confidence: Any, candidates: set[str]) -> dict:
    v = str(value).strip().lower() if value is not None else "unknown"
    c = _coerce_conf(confidence)
    if v not in candidates:
        v = "unknown"
        c = min(c, 0.2)
    if v == "unknown":
        c = min(c, 0.2)
    return {"value": v, "confidence": c}


def _sanitize_key_entities(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for x in raw:
        v = str(x).strip().lower()
        out.append(v if v in _KEY_ENTITY_CANDIDATES else "unknown")
    return out


def _default_output(note: str) -> dict:
    return {
        "static_context": {
            "weather": {"value": "unknown", "confidence": 0.0},
            "lighting": {"value": "unknown", "confidence": 0.0},
            "time_of_day": {"value": "unknown", "confidence": 0.0},
            "road_type": {"value": "unknown", "confidence": 0.0},
            "visibility": {"value": "unknown", "confidence": 0.0},
            "notes": note,
        },
        "event_description": {
            "summary": {"value": "unknown", "confidence": 0.0},
            "key_entities": [],
            "notes": note,
        },
    }


def _sanitize_scene_payload(payload: Any, fallback_note: str) -> dict:
    obj = _as_dict(payload)
    if not obj:
        return _default_output(fallback_note)

    static = obj.get("static_context", {}) if isinstance(obj.get("static_context"), dict) else {}
    event = obj.get("event_description", {}) if isinstance(obj.get("event_description"), dict) else {}

    static_context = {}
    for k, cand in _STATIC_CONTEXT_CANDIDATES.items():
        node = static.get(k, {}) if isinstance(static.get(k), dict) else {}
        static_context[k] = _sanitize_value(node.get("value"), node.get("confidence"), cand)
    static_context["notes"] = str(static.get("notes", fallback_note))

    summary_node = event.get("summary", {}) if isinstance(event.get("summary"), dict) else {}
    event_description = {
        "summary": _sanitize_value(
            summary_node.get("value"),
            summary_node.get("confidence"),
            _EVENT_SUMMARY_CANDIDATES,
        ),
        "key_entities": _sanitize_key_entities(event.get("key_entities", [])),
        "notes": str(event.get("notes", "")),
    }

    return {
        "static_context": static_context,
        "event_description": event_description,
    }


class ImageVLMRunner:
    def __init__(self, plugin: Optional[Callable[[np.ndarray, str], Any]] = None):
        self._plugin = plugin or self._load_plugin_from_env()

    def _load_plugin_from_env(self) -> Optional[Callable[[np.ndarray, str], Any]]:
        # Prefer AUTOPILOT_VQA_* naming but keep IFINDER_* for backward compatibility.
        spec = (
            os.getenv("AUTOPILOT_VQA_IMAGE_VLM_PLUGIN", "").strip()
            or os.getenv("IFINDER_IMAGE_VLM_PLUGIN", "").strip()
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

    def infer(self, bgr_frame: np.ndarray) -> dict:
        if bgr_frame is None:
            return _default_output("No frame provided")
        if not self.is_available():
            return _default_output("Runner unavailable")

        raw: Any
        try:
            raw = self._plugin(bgr_frame, SCENE_JSON_PROMPT)
        except Exception:
            return _default_output("Plugin execution failed")
        return _sanitize_scene_payload(raw, "Invalid plugin response")
