import json

import cv2
import numpy as np

from autopilot_vqa.pipeline.stage1 import Stage1Pipeline


def _write_frames(frames_dir, count=3, width=64, height=48):
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(frame, f"f{i}", (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imwrite(str(frames_dir / f"{i:06d}.jpg"), frame)


def test_stage1_health_schema_and_json_parseable(tmp_path):
    frames_dir = tmp_path / "frames"
    output_dir = tmp_path / "out"
    _write_frames(frames_dir, count=3)

    pipeline = Stage1Pipeline()
    output = pipeline.run(
        input_video=None,
        input_frames_dir=str(frames_dir),
        output_dir=str(output_dir),
        video_id="pytest_health",
    )

    json_path = output_dir / "stage1_output.json"
    assert json_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["video_id"] == "pytest_health"

    expected_top = {
        "video_id",
        "input",
        "calibration",
        "scene_understanding",
        "ego_state",
        "temporal_events",
        "uncertainty",
        "runtime",
        "version",
    }
    assert set(loaded.keys()) == expected_top
    assert set(output.keys()) == expected_top

    scene = loaded["scene_understanding"]
    assert set(scene.keys()) == {"static_context", "event_description", "vlm_runtime"}
    assert set(scene["static_context"].keys()) == {
        "weather",
        "lighting",
        "time_of_day",
        "road_type",
        "visibility",
        "notes",
    }
    assert set(scene["event_description"].keys()) == {"summary", "key_entities", "notes"}
