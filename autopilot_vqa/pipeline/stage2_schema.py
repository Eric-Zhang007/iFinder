from __future__ import annotations

from typing import Any


_ALLOWED_FRAME_SOURCE = {"raw", "undistorted"}
_ALLOWED_LANE_STATE = {"in_lane", "changing_lane", "unknown"}
_ALLOWED_UNCERT_LEVEL = {"low", "medium", "high"}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _validate_value_conf(x: Any, field_name: str) -> None:
    _require(isinstance(x, dict), f"{field_name} must be dict")
    _require(isinstance(x.get("value"), str), f"{field_name}.value must be str")
    _require(_is_num(x.get("confidence")), f"{field_name}.confidence must be number")


def validate_stage2_output(payload: dict[str, Any]) -> None:
    required_top = {
        "video_id",
        "input",
        "tracks",
        "lane",
        "hazards",
        "temporal_index",
        "uncertainty",
        "runtime",
        "version",
    }
    _require(set(payload.keys()) == required_top, "top-level fields mismatch")
    _require(isinstance(payload["video_id"], str), "video_id must be str")

    inp = payload["input"]
    _require(isinstance(inp, dict), "input must be dict")
    for k, t in (("source", str), ("width", int), ("height", int), ("frame_count", int)):
        _require(isinstance(inp.get(k), t), f"input.{k} type invalid")
    _require(_is_num(inp.get("fps")), "input.fps must be number")
    _require(inp.get("frame_source") in _ALLOWED_FRAME_SOURCE, "input.frame_source invalid")

    tracks = payload["tracks"]
    _require(isinstance(tracks, list), "tracks must be list")
    for t in tracks:
        _require(isinstance(t, dict), "track item must be dict")
        _require(isinstance(t.get("track_id"), str), "track_id must be str")
        _validate_value_conf(t.get("category"), "track.category")
        frames = t.get("frames")
        _require(isinstance(frames, list), "track.frames must be list")
        for f in frames:
            _require(isinstance(f.get("frame_idx"), int), "frame_idx must be int")
            _require(isinstance(f.get("timestamp_ms"), int), "timestamp_ms must be int")
            bbox = f.get("bbox_xyxy")
            _require(bbox is None or (isinstance(bbox, list) and len(bbox) == 4), "bbox_xyxy invalid")
            _require(f.get("mask_rle") is None or isinstance(f.get("mask_rle"), str), "mask_rle invalid")
            _require(f.get("reid_confidence") is None or _is_num(f.get("reid_confidence")), "reid_confidence invalid")
            _require(f.get("det_confidence") is None or _is_num(f.get("det_confidence")), "det_confidence invalid")

        geometry = t.get("geometry")
        _require(isinstance(geometry, dict), "track.geometry must be dict")
        _require(geometry.get("distance_median_rsu") is None or _is_num(geometry.get("distance_median_rsu")), "distance_median_rsu invalid")
        _require(isinstance(geometry.get("distance_series_rsu"), list), "distance_series_rsu must be list")
        _require(isinstance(geometry.get("yaw_rel_rad_series"), list), "yaw_rel_rad_series must be list")
        if "depth_map_source" in geometry:
            _require(isinstance(geometry.get("depth_map_source"), str), "depth_map_source invalid")
        if "depth_stats_series" in geometry and geometry.get("depth_stats_series") is not None:
            _require(isinstance(geometry.get("depth_stats_series"), list), "depth_stats_series invalid")
        attrs = geometry.get("attributes")
        _require(isinstance(attrs, dict), "attributes must be dict")
        for a in ("color", "subtype"):
            if attrs.get(a) is not None:
                _validate_value_conf(attrs[a], f"track.geometry.attributes.{a}")

        lane_loc = t.get("lane_location")
        _require(isinstance(lane_loc, dict), "lane_location must be dict")
        _require(isinstance(lane_loc.get("lane_id_series"), list), "lane_id_series must be list")
        _require(isinstance(lane_loc.get("state_series"), list), "state_series must be list")
        _require(isinstance(lane_loc.get("confidence_series"), list), "confidence_series must be list")
        for s in lane_loc.get("state_series"):
            _require(s in _ALLOWED_LANE_STATE, "invalid lane state")

        summary = t.get("summary")
        _require(isinstance(summary, dict), "track.summary must be dict")
        _require(isinstance(summary.get("first_frame"), int), "first_frame must be int")
        _require(isinstance(summary.get("last_frame"), int), "last_frame must be int")
        _require(summary.get("avg_det_confidence") is None or _is_num(summary.get("avg_det_confidence")), "avg_det_confidence invalid")
        _require(isinstance(summary.get("notes"), str), "summary.notes must be str")

    lane = payload["lane"]
    _require(isinstance(lane, dict), "lane must be dict")
    _require(isinstance(lane.get("frames"), list), "lane.frames must be list")
    for lf in lane["frames"]:
        _require(isinstance(lf.get("frame_idx"), int), "lane frame_idx must be int")
        _require(isinstance(lf.get("timestamp_ms"), int), "lane timestamp_ms must be int")
        _require(isinstance(lf.get("lane_regions"), list), "lane_regions must be list")
        for r in lf["lane_regions"]:
            _require(isinstance(r.get("lane_id"), str), "lane_id must be str")
            poly = r.get("polygon_xy")
            _require(isinstance(poly, list) and len(poly) >= 4, "polygon_xy invalid")
            _require(_is_num(r.get("confidence")), "lane confidence invalid")
        _require(lf.get("lane_lines") is None or isinstance(lf.get("lane_lines"), list), "lane_lines invalid")
        _require(isinstance(lf.get("notes"), str), "lane notes must be str")

    lane_sum = lane.get("summary")
    _require(isinstance(lane_sum, dict), "lane.summary must be dict")
    _require(isinstance(lane_sum.get("lane_count_estimate"), int), "lane_count_estimate must be int")
    _require(isinstance(lane_sum.get("notes"), str), "lane.summary.notes must be str")

    hazards = payload["hazards"]
    _require(isinstance(hazards, dict), "hazards must be dict")
    _require(isinstance(hazards.get("windows"), list), "hazards.windows must be list")
    _require(isinstance(hazards.get("params"), dict), "hazards.params must be dict")
    for w in hazards["windows"]:
        _require(isinstance(w.get("window_id"), str), "window_id must be str")
        for k in ("start_frame", "peak_frame", "end_frame"):
            _require(isinstance(w.get(k), int), f"hazards.{k} must be int")
        _require(isinstance(w.get("topk"), list), "hazard topk must be list")
        for item in w["topk"]:
            _require(isinstance(item.get("track_id"), str), "hazard track_id must be str")
            _require(_is_num(item.get("hazard_score")), "hazard_score must be number")
            _require(isinstance(item.get("reasons"), list), "hazard reasons must be list")
            ev = item.get("evidence")
            _require(isinstance(ev, dict), "hazard evidence must be dict")
            for e in ("min_distance_rsu", "ttc_proxy"):
                _require(ev.get(e) is None or _is_num(ev.get(e)), f"evidence.{e} invalid")
        _require(isinstance(w.get("notes"), str), "hazards.notes must be str")

    temporal_index = payload["temporal_index"]
    _require(isinstance(temporal_index, dict), "temporal_index must be dict")
    _require(isinstance(temporal_index.get("frames_of_interest"), list), "frames_of_interest must be list")
    _require(isinstance(temporal_index.get("sources"), dict), "temporal_index.sources must be dict")
    for flag in ("temporal_events_from_stage1", "hazard_peaks_from_stage2"):
        _require(isinstance(temporal_index["sources"].get(flag), bool), f"{flag} must be bool")

    uncertainty = payload["uncertainty"]
    _require(isinstance(uncertainty, dict), "uncertainty must be dict")
    _require(isinstance(uncertainty.get("global"), dict), "uncertainty.global must be dict")
    _require(uncertainty["global"].get("level") in _ALLOWED_UNCERT_LEVEL, "uncertainty.global.level invalid")
    _require(_is_num(uncertainty["global"].get("score")), "uncertainty.global.score invalid")
    _require(isinstance(uncertainty["global"].get("reasons"), list), "uncertainty.global.reasons invalid")

    modules = uncertainty.get("modules")
    _require(isinstance(modules, dict), "uncertainty.modules must be dict")
    for module_name in ("detection", "tracking", "depth", "lane"):
        mod = modules.get(module_name)
        _require(isinstance(mod, dict), f"uncertainty.modules.{module_name} must be dict")
        _require(mod.get("level") in _ALLOWED_UNCERT_LEVEL, f"{module_name}.level invalid")
        _require(_is_num(mod.get("score")), f"{module_name}.score invalid")
        _require(isinstance(mod.get("signals"), dict), f"{module_name}.signals invalid")

    runtime = payload["runtime"]
    _require(isinstance(runtime, dict), "runtime must be dict")
    _require(_is_num(runtime.get("total_time_sec")), "runtime.total_time_sec invalid")
    _require(isinstance(runtime.get("device"), str), "runtime.device invalid")

    version = payload["version"]
    _require(isinstance(version, dict), "version must be dict")
    _require(isinstance(version.get("config_sha1"), str), "version.config_sha1 invalid")
