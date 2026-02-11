from __future__ import annotations

from typing import Any


def associate_tracks(detections: list[dict[str, Any]], iou_threshold: float) -> list[dict[str, Any]]:
    """TODO: implement IoU/ReID-based track association for real runner outputs."""
    _ = iou_threshold
    return detections
