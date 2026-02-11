import numpy as np

class ImageVLMRunner:
    def is_available(self) -> bool:
        return False
    
    def infer(self, bgr_frame: np.ndarray) -> dict:
        if bgr_frame is None:
            return {
                "static_context": {
                    "weather": {"value": "unknown", "confidence": 0.0},
                    "lighting": {"value": "unknown", "confidence": 0.0},
                    "time_of_day": {"value": "unknown", "confidence": 0.0},
                    "road_type": {"value": "unknown", "confidence": 0.0},
                    "visibility": {"value": "unknown", "confidence": 0.0},
                    "notes": "No frame provided"
                },
                "event_description": {
                    "summary": {"value": "unknown", "confidence": 0.0},
                    "key_entities": [],
                    "notes": ""
                }
            }
        return {
            "static_context": {
                "weather": {"value": "unknown", "confidence": 0.0},
                "lighting": {"value": "unknown", "confidence": 0.0},
                "time_of_day": {"value": "unknown", "confidence": 0.0},
                "road_type": {"value": "unknown", "confidence": 0.0},
                "visibility": {"value": "unknown", "confidence": 0.0},
                "notes": "Runner unavailable"
            },
            "event_description": {
                "summary": {"value": "unknown", "confidence": 0.0},
                "key_entities": [],
                "notes": ""
            }
        }