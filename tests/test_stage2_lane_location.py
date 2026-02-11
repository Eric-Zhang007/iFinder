from autopilot_vqa.pipeline.stage2 import compute_lane_location_series


def test_lane_location_changing_lane_state():
    observations = [
        {"frame_idx": 0, "bbox_xyxy": [20.0, 30.0, 42.0, 56.0]},
        {"frame_idx": 1, "bbox_xyxy": [28.0, 30.0, 50.0, 56.0]},
        {"frame_idx": 2, "bbox_xyxy": [34.0, 30.0, 58.0, 56.0]},
    ]
    lane_frames_by_idx = {
        0: {
            "lane_regions": [
                {"lane_id": "lane_0", "polygon_xy": [[0.0, 0.0], [40.0, 0.0], [40.0, 80.0], [0.0, 80.0]], "confidence": 0.8},
                {"lane_id": "lane_1", "polygon_xy": [[40.0, 0.0], [80.0, 0.0], [80.0, 80.0], [40.0, 80.0]], "confidence": 0.8},
            ]
        },
        1: {
            "lane_regions": [
                {"lane_id": "lane_0", "polygon_xy": [[0.0, 0.0], [40.0, 0.0], [40.0, 80.0], [0.0, 80.0]], "confidence": 0.8},
                {"lane_id": "lane_1", "polygon_xy": [[40.0, 0.0], [80.0, 0.0], [80.0, 80.0], [40.0, 80.0]], "confidence": 0.8},
            ]
        },
        2: {
            "lane_regions": [
                {"lane_id": "lane_0", "polygon_xy": [[0.0, 0.0], [40.0, 0.0], [40.0, 80.0], [0.0, 80.0]], "confidence": 0.8},
                {"lane_id": "lane_1", "polygon_xy": [[40.0, 0.0], [80.0, 0.0], [80.0, 80.0], [40.0, 80.0]], "confidence": 0.8},
            ]
        },
    }

    out = compute_lane_location_series(observations, lane_frames_by_idx)
    assert "changing_lane" in out.state_series
