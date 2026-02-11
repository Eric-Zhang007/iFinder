import numpy as np
from autopilot_vqa.utils.logging import get_logger

class DroidSLAMRunner:
    def __init__(self, model_path: str = None, device: str = "cuda", extra: dict = None):
        self.model_path = model_path
        self.device = device
        self.logger = get_logger()
        self._available = False

    def is_available(self) -> bool:
        return self._available

    def estimate_poses(self, bgr_frames: list[np.ndarray], intrinsics: np.ndarray) -> list[np.ndarray]:
        self.logger.warning("DroidSLAMRunner unavailable. Returning None poses.")
        return [None] * len(bgr_frames)