import dataclasses
from dataclasses import dataclass, field
from typing import Any, Optional


OBJECT_CATEGORIES = {
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "unknown",
}


@dataclass
class ValueConfidence:
    value: str
    confidence: float


@dataclass
class DetectionObservation:
    frame_idx: int
    timestamp_ms: int
    bbox_xyxy: Optional[list[float]]
    mask_rle: Optional[str]
    reid_confidence: Optional[float]
    det_confidence: Optional[float]


@dataclass
class CategoryPrediction:
    value: str
    confidence: float


@dataclass
class TrackSummary:
    first_frame: int
    last_frame: int
    avg_det_confidence: Optional[float]
    notes: str


@dataclass
class TrackGeometryAttributes:
    color: Optional[ValueConfidence]
    subtype: Optional[ValueConfidence]


@dataclass
class TrackGeometry:
    distance_median_rsu: Optional[float]
    distance_series_rsu: list[Optional[float]]
    yaw_rel_rad_series: list[Optional[float]]
    attributes: TrackGeometryAttributes
    depth_map_source: str = "bbox_proxy"
    depth_stats_series: Optional[list[Optional[float]]] = None


@dataclass
class TrackLaneLocation:
    lane_id_series: list[Optional[str]]
    state_series: list[str]
    confidence_series: list[Optional[float]]


@dataclass
class TrackObject:
    track_id: str
    category: CategoryPrediction
    frames: list[DetectionObservation]
    geometry: TrackGeometry
    lane_location: TrackLaneLocation
    summary: TrackSummary


@dataclass
class LaneRegion:
    lane_id: str
    polygon_xy: list[list[float]]
    confidence: float


@dataclass
class LaneFrameOutput:
    frame_idx: int
    timestamp_ms: int
    lane_regions: list[LaneRegion]
    lane_lines: Optional[list[dict[str, Any]]]
    notes: str


@dataclass
class LaneSummary:
    lane_count_estimate: int
    notes: str


@dataclass
class LaneOutput:
    frames: list[LaneFrameOutput]
    summary: LaneSummary


@dataclass
class HazardEvidence:
    min_distance_rsu: Optional[float]
    ttc_proxy: Optional[float]


@dataclass
class HazardRankedTrack:
    track_id: str
    hazard_score: float
    reasons: list[str]
    evidence: HazardEvidence


@dataclass
class HazardWindow:
    window_id: str
    start_frame: int
    peak_frame: int
    end_frame: int
    topk: list[HazardRankedTrack]
    notes: str


@dataclass
class HazardsOutput:
    windows: list[HazardWindow]
    params: dict[str, Any]


@dataclass
class TemporalIndexOutput:
    frames_of_interest: list[int]
    sources: dict[str, bool]


@dataclass
class ModuleUncertainty:
    level: str
    score: float
    signals: dict[str, Any]


@dataclass
class GlobalUncertainty:
    level: str
    score: float
    reasons: list[str]


@dataclass
class UncertaintyOutput:
    global_: GlobalUncertainty
    modules: dict[str, ModuleUncertainty]


@dataclass
class RuntimeOutput:
    total_time_sec: float
    device: str
    stage2_runner: str
    random_seed: int


@dataclass
class VersionOutput:
    config_sha1: str
    stage2_schema_version: str


@dataclass
class Stage2Output:
    video_id: str
    input: dict[str, Any]
    tracks: list[TrackObject]
    lane: LaneOutput
    hazards: HazardsOutput
    temporal_index: TemporalIndexOutput
    uncertainty: dict[str, Any]
    runtime: RuntimeOutput
    version: VersionOutput


@dataclass
class RawTrack:
    track_id: str
    category: CategoryPrediction
    observations: list[DetectionObservation] = field(default_factory=list)


@dataclass
class RunnerOutput:
    tracks: list[RawTrack]
    lane_frames: list[LaneFrameOutput]
    module_signals: dict[str, dict[str, Any]]


@dataclass
class RunnerInput:
    width: int
    height: int
    fps: float
    frame_count: int
    frame_indices: list[int]


def to_dict(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        data = dataclasses.asdict(obj)
        if "global_" in data:
            data["global"] = data.pop("global_")
        return data
    if isinstance(obj, list):
        return [to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj
