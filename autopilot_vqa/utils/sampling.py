from __future__ import annotations

from typing import Any, Iterable

import numpy as np


def _to_frame(value: Any, fallback: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return int(fallback)


def _extract_window_triplet(window: Any) -> tuple[int, int, int]:
    if isinstance(window, dict):
        s = _to_frame(window.get("start_frame", 0), 0)
        p = _to_frame(window.get("peak_frame", s), s)
        e = _to_frame(window.get("end_frame", p), p)
        return s, p, e

    s = _to_frame(getattr(window, "start_frame", 0), 0)
    p = _to_frame(getattr(window, "peak_frame", s), s)
    e = _to_frame(getattr(window, "end_frame", p), p)
    return s, p, e


def _clip_frame_idx(frame_idx: int, frame_count: int) -> int:
    if frame_count <= 0:
        return 0
    return int(max(0, min(frame_count - 1, frame_idx)))


def _resample_with_limit(indices: list[int], max_frames: int) -> list[int]:
    uniq = sorted(set(indices))
    if max_frames <= 0 or len(uniq) <= max_frames:
        return uniq
    picks = np.linspace(0, len(uniq) - 1, max_frames).round().astype(int).tolist()
    return [uniq[i] for i in sorted(set(picks))]


def build_frame_indices(
    frame_count: int,
    fps: float,
    base_stride: int,
    max_frames: int,
    windows: Iterable[Any] | None = None,
    include_neighbors: bool = True,
    neighbor_radius: int = 2,
) -> list[int]:
    _ = fps  # Reserved for future time-based sampling policies.

    total = int(frame_count)
    if total <= 0:
        return []

    stride = max(1, int(base_stride))
    limit = max(1, int(max_frames))
    indices: set[int] = set(range(0, total, stride))
    indices.add(total - 1)

    radius = max(0, int(neighbor_radius))
    if windows:
        for w in windows:
            start, peak, end = _extract_window_triplet(w)
            if start > end:
                start, end = end, start
            peak = max(start, min(end, peak))

            anchors = [
                _clip_frame_idx(start, total),
                _clip_frame_idx(peak, total),
                _clip_frame_idx(end, total),
            ]
            indices.update(anchors)

            if include_neighbors and radius > 0:
                peak_idx = _clip_frame_idx(peak, total)
                for f in range(peak_idx - radius, peak_idx + radius + 1):
                    if 0 <= f < total:
                        indices.add(f)

    return _resample_with_limit(sorted(indices), limit)
