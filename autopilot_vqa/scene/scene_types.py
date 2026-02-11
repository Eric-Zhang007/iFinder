from dataclasses import dataclass
from typing import List, Optional

@dataclass
class SceneAttribute:
    value: str
    confidence: float

@dataclass
class SceneContext:
    weather: SceneAttribute
    lighting: SceneAttribute
    time_of_day: SceneAttribute
    road_type: SceneAttribute
    visibility: SceneAttribute
    notes: str