import numpy as np

class VideoVLMRunner:
    def is_available(self) -> bool:
        return False
        
    def infer(self, bgr_frames: list[np.ndarray], fps: float) -> dict:
        return {
            "event_description": {
                "summary": {"value": "unknown", "confidence": 0.0},
                "key_entities": [],
                "notes": "Runner unavailable"
            }
        }