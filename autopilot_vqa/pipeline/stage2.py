from __future__ import annotations

import json
import math
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from autopilot_vqa.io.video_reader import VideoReader
from autopilot_vqa.depth import DEIMv2Runner, DepthRunnerBase
from autopilot_vqa.perception import DinoPerceptionRunner, DummyPerceptionRunner
from autopilot_vqa.perception.attributes import infer_attributes
from autopilot_vqa.perception.depth import distance_from_bbox_proxy
from autopilot_vqa.perception.runner_base import PerceptionRunnerBase
from autopilot_vqa.perception.types import (
    HazardsOutput,
    HazardEvidence,
    HazardRankedTrack,
    HazardWindow,
    LaneOutput,
    LaneSummary,
    OBJECT_CATEGORIES,
    RunnerInput,
    TemporalIndexOutput,
    TrackGeometry,
    TrackGeometryAttributes,
    TrackLaneLocation,
    TrackObject,
    TrackSummary,
    to_dict,
)
from autopilot_vqa.perception.yaw3d import yaw_proxy_from_bbox_center
from autopilot_vqa.pipeline.stage2_schema import validate_stage2_output
from autopilot_vqa.utils.logging import get_logger
from autopilot_vqa.utils.sampling import build_frame_indices
from autopilot_vqa.utils.time import Timer
from autopilot_vqa.utils.validation import get_config_hash


class _LRUFrameLoader:
    def __init__(self, reader: VideoReader, max_cache_size: int = 8):
        self.reader = reader
        self.max_cache_size = max(1, int(max_cache_size))
        self.cache: OrderedDict[int, Any] = OrderedDict()

    def get(self, frame_idx: int):
        if frame_idx in self.cache:
            value = self.cache.pop(frame_idx)
            self.cache[frame_idx] = value
            return value

        frame = self.reader.read_frames([frame_idx])[0]
        self.cache[frame_idx] = frame
        if len(self.cache) > self.max_cache_size:
            self.cache.popitem(last=False)
        return frame


def _parse_stage1_context(stage1_output_json: Optional[str]) -> Optional[dict[str, Any]]:
    if not stage1_output_json:
        return None
    if not os.path.exists(stage1_output_json):
        raise FileNotFoundError(f"stage1_output_json not found: {stage1_output_json}")
    with open(stage1_output_json, "r", encoding="utf-8") as f:
        return json.load(f)


def _has_images(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    for p in Path(path).iterdir():
        if p.suffix.lower() in exts:
            return True
    return False


def _resolve_input_source(
    input_video: Optional[str],
    input_frames_dir: Optional[str],
    stage1_context: Optional[dict[str, Any]],
    stage1_output_json: Optional[str],
    config: dict[str, Any],
) -> tuple[str, str]:
    stage2_cfg = config.get("stage2", {})
    use_undistorted = bool(stage2_cfg.get("use_undistorted_frames_if_available", True))

    source = input_video or input_frames_dir
    frame_source = "raw"

    if source is None and stage1_context is not None:
        source = stage1_context.get("input", {}).get("source")

    if use_undistorted and stage1_output_json:
        und_dir = os.path.join(os.path.dirname(stage1_output_json), "undistorted_frames")
        if _has_images(und_dir):
            source = und_dir
            frame_source = "undistorted"

    if not source:
        raise ValueError("No input source. provide --video/--frames_dir or stage1_output_json with input.source")

    return source, frame_source


def _collect_event_windows(stage1_context: Optional[dict[str, Any]]) -> list[dict[str, int]]:
    if not stage1_context:
        return []
    temporal = stage1_context.get("temporal_events", {})
    candidates = temporal.get("candidates", []) if isinstance(temporal, dict) else []
    windows: list[dict[str, int]] = []
    for idx, ev in enumerate(candidates):
        try:
            s = int(ev.get("start_frame", 0))
            p = int(ev.get("peak_frame", s))
            e = int(ev.get("end_frame", p))
            if s > e:
                s, e = e, s
            if p < s:
                p = s
            if p > e:
                p = e
            windows.append(
                {
                    "window_id": str(ev.get("event_id", f"stage1_evt_{idx}")),
                    "start_frame": s,
                    "peak_frame": p,
                    "end_frame": e,
                }
            )
        except Exception:
            continue
    return windows


def _sample_frames(
    total_frames: int,
    fps: float,
    config: dict[str, Any],
    event_windows: list[dict[str, int]],
) -> list[int]:
    stage2_cfg = config.get("stage2", {})
    sampling_cfg = stage2_cfg.get("sampling", {})
    base_stride = max(1, int(sampling_cfg.get("base_stride", 5)))
    max_frames = max(1, int(sampling_cfg.get("max_frames", 200)))
    use_events = bool(sampling_cfg.get("use_stage1_events", True))
    include_neighbors = bool(sampling_cfg.get("include_neighbors", True))
    neighbor_radius = int(sampling_cfg.get("neighbor_radius", 2))
    windows = event_windows if use_events else None
    return build_frame_indices(
        frame_count=total_frames,
        fps=fps,
        base_stride=base_stride,
        max_frames=max_frames,
        windows=windows,
        include_neighbors=include_neighbors,
        neighbor_radius=neighbor_radius,
    )


def _bbox_area(bbox_xyxy: Optional[list[float]]) -> float:
    if bbox_xyxy is None:
        return 0.0
    x1, y1, x2, y2 = bbox_xyxy
    return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))


def _bbox_center(bbox_xyxy: Optional[list[float]]) -> tuple[float, float]:
    if bbox_xyxy is None:
        return 0.0, 0.0
    x1, y1, x2, y2 = bbox_xyxy
    return 0.5 * (float(x1) + float(x2)), 0.5 * (float(y1) + float(y2))


def _bbox_mean_depth_for_frame(depth_map: Optional[np.ndarray], bbox_xyxy: Optional[list[float]]) -> Optional[float]:
    if depth_map is None or bbox_xyxy is None:
        return None
    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    xi1 = int(max(0, min(w - 1, math.floor(x1))))
    yi1 = int(max(0, min(h - 1, math.floor(y1))))
    xi2 = int(max(xi1 + 1, min(w, math.ceil(x2))))
    yi2 = int(max(yi1 + 1, min(h, math.ceil(y2))))
    crop = depth_map[yi1:yi2, xi1:xi2]
    if crop.size == 0:
        return None
    return float(np.nanmean(crop))


def _poly_to_rect(poly: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def _intersect_area_rects(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1))


def compute_lane_location_series(
    observations: list[dict[str, Any]],
    lane_frames_by_idx: dict[int, dict[str, Any]],
) -> TrackLaneLocation:
    lane_ids: list[Optional[str]] = []
    states: list[str] = []
    confs: list[Optional[float]] = []

    overlap_change_threshold = 0.2

    for obs in observations:
        frame_idx = int(obs["frame_idx"])
        bbox = obs.get("bbox_xyxy")
        lane_frame = lane_frames_by_idx.get(frame_idx)
        if bbox is None or lane_frame is None:
            lane_ids.append(None)
            states.append("unknown")
            confs.append(None)
            continue

        brect = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        barea = max(1e-6, _bbox_area(bbox))
        overlaps: list[tuple[str, float, float]] = []
        cx, cy = _bbox_center(bbox)

        for region in lane_frame.get("lane_regions", []):
            rrect = _poly_to_rect(region.get("polygon_xy", []))
            inter = _intersect_area_rects(brect, rrect)
            ratio = inter / barea
            rx1, ry1, rx2, ry2 = rrect
            in_region = (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2)
            if ratio > 0.0 or in_region:
                overlaps.append((str(region["lane_id"]), float(ratio), float(region.get("confidence", 0.5))))

        if not overlaps:
            lane_ids.append(None)
            states.append("unknown")
            confs.append(None)
            continue

        overlaps.sort(key=lambda x: x[1], reverse=True)
        best_lane, best_ratio, best_lane_conf = overlaps[0]
        second_ratio = overlaps[1][1] if len(overlaps) > 1 else 0.0

        lane_ids.append(best_lane)
        confs.append(float(max(0.0, min(1.0, 0.7 * best_ratio + 0.3 * best_lane_conf))))

        if second_ratio >= overlap_change_threshold and best_ratio >= overlap_change_threshold:
            states.append("changing_lane")
        else:
            states.append("in_lane")

    # Detect rapid center-lane switching as lane change signal.
    for i in range(1, len(lane_ids)):
        prev_lane = lane_ids[i - 1]
        cur_lane = lane_ids[i]
        if prev_lane is not None and cur_lane is not None and prev_lane != cur_lane:
            states[i - 1] = "changing_lane"
            states[i] = "changing_lane"

    return TrackLaneLocation(lane_id_series=lane_ids, state_series=states, confidence_series=confs)


def _compute_track_geometry(
    observations: list[dict[str, Any]],
    image_width: int,
    seed: int,
    track_id: str,
    depth_maps_by_frame: Optional[dict[int, np.ndarray]] = None,
    preferred_depth_source: str = "bbox_proxy",
) -> TrackGeometry:
    dist_series: list[Optional[float]] = []
    yaw_series: list[Optional[float]] = []
    depth_stats_series: list[Optional[float]] = []
    non_null_dist: list[float] = []

    track_seed = seed + sum(ord(c) for c in track_id)
    for obs in observations:
        bbox = obs.get("bbox_xyxy")
        if bbox is None:
            dist_series.append(None)
            yaw_series.append(None)
            depth_stats_series.append(None)
            continue

        base = distance_from_bbox_proxy(bbox)
        rng = np.random.RandomState(track_seed + int(obs["frame_idx"]))
        noise = (float(rng.rand()) - 0.5) * 0.02
        val = None if base is None else max(0.0, float(base + noise))
        dist_series.append(val)
        if val is not None:
            non_null_dist.append(val)

        yaw_series.append(yaw_proxy_from_bbox_center(bbox, image_width))
        depth_stats_series.append(
            _bbox_mean_depth_for_frame(
                depth_map=depth_maps_by_frame.get(int(obs["frame_idx"])) if depth_maps_by_frame else None,
                bbox_xyxy=bbox,
            )
        )

    median = float(np.median(non_null_dist)) if non_null_dist else None

    return TrackGeometry(
        distance_median_rsu=median,
        distance_series_rsu=dist_series,
        yaw_rel_rad_series=yaw_series,
        attributes=TrackGeometryAttributes(
            color=infer_attributes(None).get("color"),
            subtype=infer_attributes(None).get("subtype"),
        ),
        depth_map_source=preferred_depth_source,
        depth_stats_series=depth_stats_series,
    )


def _avg_det_conf(observations: list[dict[str, Any]]) -> Optional[float]:
    vals = [float(o["det_confidence"]) for o in observations if o.get("det_confidence") is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _category_safe(raw: dict[str, Any]) -> dict[str, Any]:
    value = str(raw.get("value", "unknown"))
    if value not in OBJECT_CATEGORIES:
        value = "unknown"
    conf = float(raw.get("confidence", 0.0))
    conf = float(max(0.0, min(1.0, conf)))
    return {"value": value, "confidence": conf}


def _window_track_score(
    track: dict[str, Any],
    start_frame: int,
    end_frame: int,
    weights: dict[str, float],
    ego_lane_id: str,
) -> tuple[float, list[str], dict[str, Optional[float]]]:
    frames = track["frames"]
    geom = track["geometry"]
    lane_loc = track["lane_location"]

    selected_idx = [i for i, f in enumerate(frames) if start_frame <= int(f["frame_idx"]) <= end_frame]
    if not selected_idx:
        return 0.0, [], {"min_distance_rsu": None, "ttc_proxy": None}

    dists = [geom["distance_series_rsu"][i] for i in selected_idx if geom["distance_series_rsu"][i] is not None]
    yaws = [geom["yaw_rel_rad_series"][i] for i in selected_idx if geom["yaw_rel_rad_series"][i] is not None]
    lanes = [lane_loc["lane_id_series"][i] for i in selected_idx]

    reasons: list[str] = []

    dist_decrease = 0.0
    ttc_proxy = None
    min_distance = min(dists) if dists else None
    if len(dists) >= 2:
        dist_decrease = max(0.0, float(dists[0] - dists[-1]))
        if dist_decrease > 0.0:
            ttc_proxy = float(dists[-1] / (dist_decrease / max(1, len(dists) - 1)))
    if dist_decrease > 0.0:
        reasons.append("distance_decreasing")

    in_lane = 1.0 if any(l == ego_lane_id for l in lanes if l is not None) else 0.0
    if in_lane > 0.0:
        reasons.append("in_ego_lane")

    yaw_center = 0.0
    if yaws:
        yaw_center = float(max(0.0, 1.0 - (sum(abs(y) for y in yaws) / len(yaws)) / math.pi))
    if yaw_center > 0.5:
        reasons.append("yaw_towards_center")

    score = (
        float(weights.get("distance_decrease", 0.5)) * dist_decrease
        + float(weights.get("in_ego_lane", 0.3)) * in_lane
        + float(weights.get("yaw_towards_center", 0.2)) * yaw_center
    )

    return score, reasons, {"min_distance_rsu": min_distance, "ttc_proxy": ttc_proxy}


def build_hazards_output(
    tracks: list[dict[str, Any]],
    stage1_event_windows: list[dict[str, int]],
    config: dict[str, Any],
    total_frames: int,
) -> HazardsOutput:
    hazards_cfg = config.get("stage2", {}).get("hazards", {})
    topk = max(1, int(hazards_cfg.get("topk", 5)))
    weights = hazards_cfg.get(
        "score_weights",
        {"distance_decrease": 0.5, "in_ego_lane": 0.3, "yaw_towards_center": 0.2},
    )

    windows = stage1_event_windows
    if not windows and total_frames > 0:
        start = 0
        peak = max(0, total_frames // 2)
        end = max(0, total_frames - 1)
        windows = [{"window_id": "stage2_auto_0", "start_frame": start, "peak_frame": peak, "end_frame": end}]

    out_windows: list[HazardWindow] = []
    for w_idx, w in enumerate(windows):
        scores: list[HazardRankedTrack] = []
        for t in tracks:
            score, reasons, evidence = _window_track_score(
                track=t,
                start_frame=int(w["start_frame"]),
                end_frame=int(w["end_frame"]),
                weights=weights,
                ego_lane_id="lane_1",
            )
            scores.append(
                HazardRankedTrack(
                    track_id=str(t["track_id"]),
                    hazard_score=float(score),
                    reasons=reasons,
                    evidence=HazardEvidence(
                        min_distance_rsu=evidence["min_distance_rsu"],
                        ttc_proxy=evidence["ttc_proxy"],
                    ),
                )
            )
        scores.sort(key=lambda x: x.hazard_score, reverse=True)
        out_windows.append(
            HazardWindow(
                window_id=str(w.get("window_id", f"window_{w_idx}")),
                start_frame=int(w["start_frame"]),
                peak_frame=int(w["peak_frame"]),
                end_frame=int(w["end_frame"]),
                topk=scores[:topk],
                notes=(
                    "from_stage1_temporal_events"
                    if stage1_event_windows
                    else "auto_generated_from_stage2_proxies"
                ),
            )
        )

    return HazardsOutput(windows=out_windows, params={"topk": topk, "score_weights": weights})


def compute_uncertainty(
    module_signals: dict[str, dict[str, Any]],
    tracks: list[dict[str, Any]],
    lane_frames: list[dict[str, Any]],
    config: dict[str, Any],
    runner_fallback_note: Optional[str],
) -> dict[str, Any]:
    weights = config.get("stage2", {}).get("uncertainty", {}).get(
        "weights",
        {"detection": 0.25, "tracking": 0.25, "depth": 0.25, "lane": 0.25},
    )

    avg_det = []
    for t in tracks:
        for f in t["frames"]:
            if f.get("det_confidence") is not None:
                avg_det.append(float(f["det_confidence"]))
    avg_det_conf = float(sum(avg_det) / len(avg_det)) if avg_det else 0.0

    detection_score = float(max(0.0, min(1.0, 1.0 - avg_det_conf)))
    tracking_score = 0.1 if tracks else 0.9

    depth_vals = []
    for t in tracks:
        depth_vals.extend([d for d in t["geometry"]["distance_series_rsu"] if d is not None])
    depth_missing = 1.0
    if tracks:
        expected = sum(len(t["geometry"]["distance_series_rsu"]) for t in tracks)
        depth_missing = 1.0 - (len(depth_vals) / max(1, expected))
    depth_score = float(max(0.0, min(1.0, depth_missing)))

    lane_conf = []
    for lf in lane_frames:
        for region in lf.get("lane_regions", []):
            lane_conf.append(float(region.get("confidence", 0.0)))
    avg_lane_conf = float(sum(lane_conf) / len(lane_conf)) if lane_conf else 0.0
    lane_score = float(max(0.0, min(1.0, 1.0 - avg_lane_conf)))

    modules = {
        "detection": {
            "level": "high" if detection_score >= 0.7 else ("medium" if detection_score >= 0.4 else "low"),
            "score": detection_score,
            "signals": {"avg_det_confidence": avg_det_conf, **module_signals.get("detection", {})},
        },
        "tracking": {
            "level": "high" if tracking_score >= 0.7 else ("medium" if tracking_score >= 0.4 else "low"),
            "score": tracking_score,
            "signals": {"track_count": len(tracks), **module_signals.get("tracking", {})},
        },
        "depth": {
            "level": "high" if depth_score >= 0.7 else ("medium" if depth_score >= 0.4 else "low"),
            "score": depth_score,
            "signals": {"missing_ratio": depth_missing, **module_signals.get("depth", {})},
        },
        "lane": {
            "level": "high" if lane_score >= 0.7 else ("medium" if lane_score >= 0.4 else "low"),
            "score": lane_score,
            "signals": {"avg_lane_confidence": avg_lane_conf, **module_signals.get("lane", {})},
        },
    }

    w_det = float(weights.get("detection", 0.25))
    w_trk = float(weights.get("tracking", 0.25))
    w_dep = float(weights.get("depth", 0.25))
    w_lane = float(weights.get("lane", 0.25))
    w_sum = max(1e-6, w_det + w_trk + w_dep + w_lane)
    global_score = (
        w_det * detection_score + w_trk * tracking_score + w_dep * depth_score + w_lane * lane_score
    ) / w_sum

    reasons = []
    if avg_det_conf < 0.5:
        reasons.append("low_detection_confidence")
    if depth_missing > 0.5:
        reasons.append("depth_proxy_sparse")
    if avg_lane_conf < 0.5:
        reasons.append("weak_lane_confidence")
    if runner_fallback_note:
        reasons.append("runner_fallback_to_dummy")

    global_level = "high" if global_score >= 0.7 else ("medium" if global_score >= 0.4 else "low")
    return {
        "global": {"level": global_level, "score": float(global_score), "reasons": reasons},
        "modules": modules,
    }


class Stage2Pipeline:
    def __init__(self, config_path: Optional[str] = None):
        self.logger = get_logger()
        self.config: dict[str, Any] = {}
        if config_path and os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f) or {}
        else:
            default_path = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
            if default_path.exists():
                with open(default_path, "r", encoding="utf-8") as f:
                    self.config = yaml.safe_load(f) or {}

        self.timer = Timer()

    def _select_perception_backend(self, runner_name: str) -> str:
        env_backend = os.getenv("AUTOPILOT_VQA_STAGE2_PERCEPTION_BACKEND")
        if runner_name:
            return runner_name
        if env_backend:
            return str(env_backend)
        return str(self.config.get("stage2", {}).get("perception", {}).get("backend", "dummy"))

    def _build_runner(
        self,
        runner_name: str,
        seed: int,
        runners: Optional[dict[str, Any]],
    ) -> tuple[PerceptionRunnerBase, Optional[str]]:
        if runners and runner_name in runners:
            runner = runners[runner_name]
            if isinstance(runner, PerceptionRunnerBase):
                return runner, None

        if runner_name == "dummy":
            return DummyPerceptionRunner(seed=seed), None
        if runner_name == "dino":
            dino_cfg = self.config.get("stage2", {}).get("perception", {}).get("dino", {})
            dino = DinoPerceptionRunner(config=dino_cfg)
            if dino.is_available():
                return dino, None
            reason = dino.get_unavailable_reason() or "DinoPerceptionRunner unavailable"
            if dino.allow_fallback_to_dummy:
                return DummyPerceptionRunner(seed=seed), f"{reason}; fallback to DummyPerceptionRunner"
            return dino, reason

        return DummyPerceptionRunner(seed=seed), f"Unknown runner={runner_name}, fallback to DummyPerceptionRunner"

    def _build_depth_runner(self, depth_backend: str) -> tuple[Optional[DepthRunnerBase], Optional[str]]:
        if depth_backend == "none":
            return None, "depth backend disabled"
        if depth_backend == "deimv2":
            deim_cfg = self.config.get("stage2", {}).get("depth", {}).get("deimv2", {})
            runner = DEIMv2Runner(config=deim_cfg)
            if runner.is_available():
                return runner, None
            return runner, runner.get_unavailable_reason()
        if depth_backend == "future_dino_head":
            return None, "future_dino_head not implemented"
        return None, f"unknown depth backend: {depth_backend}"

    def run(
        self,
        input_video: Optional[str],
        input_frames_dir: Optional[str],
        output_dir: str,
        stage1_output_json: Optional[str] = None,
        runner_name: Optional[str] = None,
        video_id: Optional[str] = None,
        runners: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        self.timer.start()
        os.makedirs(output_dir, exist_ok=True)

        stage1_context = _parse_stage1_context(stage1_output_json)
        source, frame_source = _resolve_input_source(
            input_video=input_video,
            input_frames_dir=input_frames_dir,
            stage1_context=stage1_context,
            stage1_output_json=stage1_output_json,
            config=self.config,
        )

        reader = VideoReader(source)
        try:
            total_frames = int(reader.total_frames)
            if total_frames <= 0:
                raise ValueError("Input has zero frames")

            if not video_id:
                if stage1_context and isinstance(stage1_context.get("video_id"), str):
                    video_id = stage1_context["video_id"]
                else:
                    video_id = os.path.basename(source)

            stage2_cfg = self.config.get("stage2", {})
            random_seed = int(stage2_cfg.get("random_seed", 12345))
            perception_backend = self._select_perception_backend(str(runner_name) if runner_name else "")
            depth_backend = str(os.getenv("AUTOPILOT_VQA_STAGE2_DEPTH_BACKEND", stage2_cfg.get("depth", {}).get("backend", "none")))

            event_windows = _collect_event_windows(stage1_context)
            frame_indices = _sample_frames(
                total_frames=total_frames,
                fps=float(reader.fps),
                config=self.config,
                event_windows=event_windows,
            )

            loader = _LRUFrameLoader(reader=reader, max_cache_size=8)
            runner, fallback_note = self._build_runner(perception_backend, random_seed, runners)
            runner_input = RunnerInput(
                width=int(reader.width),
                height=int(reader.height),
                fps=float(reader.fps),
                frame_count=total_frames,
                frame_indices=frame_indices,
            )

            runner_output = runner.run(
                runner_input=runner_input,
                frame_loader=loader.get,
                config=self.config,
                stage1_context=stage1_context,
            )
            depth_runner, depth_note = self._build_depth_runner(depth_backend)
            depth_maps_by_frame: dict[int, np.ndarray] = {}
            depth_map_source = "bbox_proxy"
            if depth_runner and depth_runner.is_available():
                for frame_idx in frame_indices:
                    frame = loader.get(frame_idx)
                    if frame is None:
                        continue
                    depth_map = depth_runner.estimate_depth(frame)
                    if depth_map is not None:
                        depth_maps_by_frame[int(frame_idx)] = depth_map
                if depth_maps_by_frame:
                    depth_map_source = "deimv2" if depth_backend == "deimv2" else "unknown"
            elif depth_backend == "future_dino_head":
                depth_map_source = "dino_head"
            else:
                depth_map_source = "bbox_proxy"

            lane_frames_sorted = sorted(runner_output.lane_frames, key=lambda x: x.frame_idx)
            lane_output = LaneOutput(
                frames=lane_frames_sorted,
                summary=LaneSummary(
                    lane_count_estimate=len(lane_frames_sorted[0].lane_regions) if lane_frames_sorted else 0,
                    notes=(
                        "dummy lane summary"
                        if isinstance(runner, DummyPerceptionRunner)
                        else "runner lane summary"
                    ),
                ),
            )
            lane_frames_dict = {
                lf.frame_idx: {
                    "frame_idx": lf.frame_idx,
                    "timestamp_ms": lf.timestamp_ms,
                    "lane_regions": [to_dict(r) for r in lf.lane_regions],
                    "lane_lines": lf.lane_lines,
                    "notes": lf.notes,
                }
                for lf in lane_frames_sorted
            }

            tracks_out: list[TrackObject] = []
            tracks_dicts: list[dict[str, Any]] = []
            for raw_track in runner_output.tracks:
                observations = [to_dict(o) for o in sorted(raw_track.observations, key=lambda x: x.frame_idx)]
                geom = _compute_track_geometry(
                    observations=observations,
                    image_width=int(reader.width),
                    seed=random_seed,
                    track_id=raw_track.track_id,
                    depth_maps_by_frame=depth_maps_by_frame,
                    preferred_depth_source=depth_map_source,
                )
                lane_loc = compute_lane_location_series(observations, lane_frames_dict)

                first_frame = min((int(o["frame_idx"]) for o in observations), default=0)
                last_frame = max((int(o["frame_idx"]) for o in observations), default=0)

                obj = TrackObject(
                    track_id=raw_track.track_id,
                    category=type(raw_track.category)(**_category_safe(to_dict(raw_track.category))),
                    frames=raw_track.observations,
                    geometry=geom,
                    lane_location=lane_loc,
                    summary=TrackSummary(
                        first_frame=first_frame,
                        last_frame=last_frame,
                        avg_det_confidence=_avg_det_conf(observations),
                        notes=(
                            f"{'dummy' if isinstance(runner, DummyPerceptionRunner) else 'runner'} track summary; "
                            f"depth_source={depth_map_source}"
                        ),
                    ),
                )
                tracks_out.append(obj)
                tracks_dicts.append(to_dict(obj))

            hazards_output = build_hazards_output(
                tracks=tracks_dicts,
                stage1_event_windows=event_windows,
                config=self.config,
                total_frames=total_frames,
            )

            hazard_peaks = [int(w.peak_frame) for w in hazards_output.windows]
            event_anchor_frames = []
            for w in event_windows:
                event_anchor_frames.extend([w["start_frame"], w["peak_frame"], w["end_frame"]])
            frames_of_interest = sorted(set(frame_indices + event_anchor_frames + hazard_peaks))
            temporal_index = TemporalIndexOutput(
                frames_of_interest=frames_of_interest,
                sources={
                    "temporal_events_from_stage1": bool(event_windows),
                    "hazard_peaks_from_stage2": bool(hazard_peaks),
                },
            )

            uncertainty = compute_uncertainty(
                module_signals=runner_output.module_signals,
                tracks=tracks_dicts,
                lane_frames=[to_dict(x) for x in lane_frames_sorted],
                config=self.config,
                runner_fallback_note=fallback_note,
            )
            if depth_note:
                uncertainty["modules"]["depth"]["signals"]["backend_note"] = depth_note
                uncertainty["global"]["reasons"].append("depth_backend_unavailable_or_disabled")

            self.timer.stop()
            output = {
                "video_id": str(video_id),
                "input": {
                    "source": source,
                    "frame_source": frame_source,
                    "width": int(reader.width),
                    "height": int(reader.height),
                    "fps": float(reader.fps),
                    "frame_count": int(total_frames),
                },
                "tracks": [to_dict(t) for t in tracks_out],
                "lane": to_dict(lane_output),
                "hazards": to_dict(hazards_output),
                "temporal_index": to_dict(temporal_index),
                "uncertainty": uncertainty,
                "runtime": {
                    "total_time_sec": float(self.timer.elapsed()),
                    "device": "cpu",
                    "stage2_runner": runner.name,
                    "perception_backend": perception_backend,
                    "depth_backend": depth_backend,
                    "random_seed": random_seed,
                    "fallback_note": fallback_note,
                    "depth_note": depth_note,
                },
                "version": {
                    "config_sha1": get_config_hash(self.config),
                    "stage2_schema_version": "1.0.0",
                },
            }

            validate_stage2_output(output)
            out_path = os.path.join(output_dir, "stage2_output.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(output, f, indent=2)

            self.logger.info(f"Stage2 output written to {out_path}")
            return output
        finally:
            reader.close()
