from dataclasses import dataclass
import numpy as np
from typing import Optional, List

@dataclass
class EgoPose:
    frame_idx: int
    timestamp_ms: int
    T: np.ndarray 
    valid: bool

@dataclass
class EgoMotion:
    frame_idx: int
    timestamp_ms: int
    yaw_rad: Optional[float]
    delta_yaw_rad: Optional[float]
    yaw_rate_rps: Optional[float]
    speed_rsu: Optional[float]
    accel_rsu2: Optional[float]
    jerk_rsu3: Optional[float]
    straight_or_turn: str
    moving_or_stopped: str
    quality_confidence: float
    quality_notes: str

@dataclass
class TemporalEvent:
    event_id: str
    start_frame: int
    peak_frame: int
    end_frame: int
    scores: dict
    confidence: float
    notes: str