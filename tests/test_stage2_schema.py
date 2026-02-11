import json

import cv2
import numpy as np

from autopilot_vqa.pipeline.stage2 import Stage2Pipeline


def _write_frames(frames_dir, count=6, width=96, height=64):
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(frame, f"f{i}", (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imwrite(str(frames_dir / f"{i:06d}.jpg"), frame)


def test_stage2_output_schema_parseable(tmp_path):
    frames_dir = tmp_path / "frames"
    out_dir = tmp_path / "out"
    _write_frames(frames_dir, count=8)

    p = Stage2Pipeline()
    out = p.run(
        input_video=None,
        input_frames_dir=str(frames_dir),
        output_dir=str(out_dir),
        runner_name="dummy",
        video_id="stage2_schema_pytest",
    )

    json_path = out_dir / "stage2_output.json"
    assert json_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))

    expected_top = {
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
    assert set(loaded.keys()) == expected_top
    assert set(out.keys()) == expected_top

    assert isinstance(loaded["tracks"], list)
    assert len(loaded["tracks"]) > 0
    t0 = loaded["tracks"][0]
    assert "track_id" in t0
    assert "category" in t0 and "value" in t0["category"] and "confidence" in t0["category"]
    assert "frames" in t0 and isinstance(t0["frames"], list)
    assert "geometry" in t0 and "distance_series_rsu" in t0["geometry"]
    assert "lane_location" in t0 and "state_series" in t0["lane_location"]

    lane = loaded["lane"]
    assert "frames" in lane and "summary" in lane
    assert isinstance(lane["frames"], list)

    hazards = loaded["hazards"]
    assert "windows" in hazards and "params" in hazards
    assert isinstance(hazards["windows"], list)
