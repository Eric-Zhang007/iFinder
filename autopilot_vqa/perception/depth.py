from __future__ import annotations

from typing import Optional


def distance_from_bbox_proxy(bbox_xyxy: Optional[list[float]]) -> Optional[float]:
    """Simple placeholder depth proxy for future depth head integration."""
    if bbox_xyxy is None:
        return None
    x1, y1, x2, y2 = bbox_xyxy
    h = max(1.0, float(y2 - y1))
    return 1.0 / h
