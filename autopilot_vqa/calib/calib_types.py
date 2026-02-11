from dataclasses import dataclass
import numpy as np
from typing import Optional

@dataclass
class CalibResult:
    K: np.ndarray
    dist_coeffs: np.ndarray
    distortion_model: str
    confidence: Optional[float]
    reproj_error_px: Optional[float]
    notes: str