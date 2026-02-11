from __future__ import annotations

import math
from typing import Any, Callable, Optional

import numpy as np

from autopilot_vqa.perception.runner_base import PerceptionRunnerBase
from autopilot_vqa.perception.types import (
    CategoryPrediction,
    DetectionObservation,
    LaneFrameOutput,
    LaneRegion,
    RawTrack,
    RunnerInput,
    RunnerOutput,
)


class DummyPerceptionRunner(PerceptionRunnerBase):
    name = "dummy"

    def __init__(self, seed: int = 123):
        self.seed = int(seed)

    def run(
        self,
        runner_input: RunnerInput,
        frame_loader: Callable[[int], Optional[Any]],
        config: dict[str, Any],
        stage1_context: Optional[dict[str, Any]] = None,
    ) -> RunnerOutput:
        lane_count = int(config.get("lane", {}).get("lane_count_dummy", 3))
        max_obj = int(config.get("detection", {}).get("max_objects_per_frame", 50))
        width = int(runner_input.width)
        height = int(runner_input.height)
        fps = float(runner_input.fps)

        # Touch a few frames to keep interface parity with real runners.
        for i in runner_input.frame_indices[: min(3, len(runner_input.frame_indices))]:
            _ = frame_loader(i)

        lane_frames = [
            self._make_lane_frame(i, width, height, fps, lane_count)
            for i in runner_input.frame_indices
        ]

        base_tracks = self._base_tracks(width, height)
        tracks: list[RawTrack] = []
        for t_idx, spec in enumerate(base_tracks):
            track = RawTrack(
                track_id=spec["track_id"],
                category=CategoryPrediction(value=spec["category"], confidence=spec["cat_conf"]),
                observations=[],
            )
            for frame_idx in runner_input.frame_indices:
                bbox = self._bbox_for_track(frame_idx, width, height, spec)
                det_conf = self._confidence(frame_idx, t_idx)
                reid_conf = self._reid_confidence(frame_idx, t_idx)
                ts = int(round(frame_idx * 1000.0 / max(fps, 1e-6)))
                track.observations.append(
                    DetectionObservation(
                        frame_idx=frame_idx,
                        timestamp_ms=ts,
                        bbox_xyxy=bbox,
                        mask_rle=None,
                        reid_confidence=reid_conf,
                        det_confidence=det_conf,
                    )
                )
            tracks.append(track)

        if len(tracks) > max_obj:
            tracks = tracks[:max_obj]

        return RunnerOutput(
            tracks=tracks,
            lane_frames=lane_frames,
            module_signals={
                "detection": {"runner": self.name, "avg_confidence": 0.78},
                "tracking": {"runner": self.name, "id_switch_count": 0},
                "depth": {"runner": self.name, "proxy": "bbox_inverse_scale"},
                "lane": {"runner": self.name, "lane_count": lane_count},
            },
        )

    def _make_lane_frame(
        self,
        frame_idx: int,
        width: int,
        height: int,
        fps: float,
        lane_count: int,
    ) -> LaneFrameOutput:
        lane_count = max(1, lane_count)
        lane_w = width / float(lane_count)
        regions: list[LaneRegion] = []
        for i in range(lane_count):
            x1 = float(i * lane_w)
            x2 = float((i + 1) * lane_w if i < lane_count - 1 else width)
            poly = [[x1, 0.0], [x2, 0.0], [x2, float(height)], [x1, float(height)]]
            conf = 0.6 + 0.1 * ((i + frame_idx) % 3)
            regions.append(LaneRegion(lane_id=f"lane_{i}", polygon_xy=poly, confidence=min(conf, 0.8)))

        return LaneFrameOutput(
            frame_idx=frame_idx,
            timestamp_ms=int(round(frame_idx * 1000.0 / max(fps, 1e-6))),
            lane_regions=regions,
            lane_lines=None,
            notes="dummy lane split by equal-width vertical regions",
        )

    def _base_tracks(self, width: int, height: int) -> list[dict[str, Any]]:
        w = float(width)
        h = float(height)
        return [
            {
                "track_id": "trk_00001",
                "category": "car",
                "cat_conf": 0.91,
                "x": 0.22 * w,
                "y": 0.60 * h,
                "bw": 0.18 * w,
                "bh": 0.26 * h,
                "vx": 0.9,
                "vy": 0.0,
            },
            {
                "track_id": "trk_00002",
                "category": "truck",
                "cat_conf": 0.86,
                "x": 0.58 * w,
                "y": 0.56 * h,
                "bw": 0.22 * w,
                "bh": 0.30 * h,
                "vx": -0.55,
                "vy": 0.0,
            },
            {
                "track_id": "trk_00003",
                "category": "pedestrian",
                "cat_conf": 0.79,
                "x": 0.43 * w,
                "y": 0.66 * h,
                "bw": 0.08 * w,
                "bh": 0.17 * h,
                "vx": 0.35,
                "vy": 0.0,
            },
        ]

    def _bbox_for_track(self, frame_idx: int, width: int, height: int, spec: dict[str, Any]) -> list[float]:
        x = float(spec["x"] + spec["vx"] * frame_idx)
        y = float(spec["y"] + spec["vy"] * frame_idx)
        bw = float(spec["bw"])
        bh = float(spec["bh"])

        x1 = max(0.0, min(x, width - 2.0))
        y1 = max(0.0, min(y, height - 2.0))
        x2 = max(x1 + 1.0, min(x + bw, float(width)))
        y2 = max(y1 + 1.0, min(y + bh, float(height)))
        return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]

    def _confidence(self, frame_idx: int, track_idx: int) -> float:
        c = 0.72 + 0.12 * math.sin(0.15 * frame_idx + track_idx)
        return float(max(0.5, min(0.95, c)))

    def _reid_confidence(self, frame_idx: int, track_idx: int) -> float:
        rng = np.random.RandomState(self.seed + track_idx * 1000 + frame_idx)
        c = 0.74 + 0.06 * float(rng.rand())
        return float(max(0.5, min(0.95, c)))
