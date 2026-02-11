import json
from pathlib import Path

import cv2
import numpy as np

from scripts.run_e2e import run_e2e
from autopilot_vqa.pipeline.stage2 import Stage2Pipeline


def _write_frames(frames_dir: Path, count: int = 6, width: int = 80, height: int = 60):
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(frame, f"{i}", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imwrite(str(frames_dir / f"{i:06d}.jpg"), frame)


def test_run_e2e_smoke_outputs_and_consistency(tmp_path):
    frames_dir = tmp_path / "frames"
    output_dir = tmp_path / "out"
    _write_frames(frames_dir, count=6)

    run_e2e(
        input_video=None,
        input_frames_dir=str(frames_dir),
        output_dir=str(output_dir),
        runner_name="dummy",
    )

    s1 = output_dir / "stage1" / "stage1_output.json"
    s2 = output_dir / "stage2" / "stage2_output.json"
    assert s1.exists()
    assert s2.exists()

    j1 = json.loads(s1.read_text(encoding="utf-8"))
    j2 = json.loads(s2.read_text(encoding="utf-8"))

    assert j1["input"]["fps"] == j2["input"]["fps"]
    assert j1["input"]["frame_count"] == j2["input"]["frame_count"]
    assert "windows" in j2["hazards"]


def test_stage2_reuses_stage1_temporal_windows_when_provided(tmp_path):
    frames_dir = tmp_path / "frames2"
    out_dir = tmp_path / "out2"
    _write_frames(frames_dir, count=8)

    stage1_stub = {
        "video_id": "stub",
        "input": {"source": str(frames_dir)},
        "temporal_events": {
            "candidates": [
                {
                    "event_id": "evt_custom",
                    "start_frame": 1,
                    "peak_frame": 3,
                    "end_frame": 6,
                }
            ]
        },
    }
    stage1_json = tmp_path / "stage1_output_stub.json"
    stage1_json.write_text(json.dumps(stage1_stub), encoding="utf-8")

    p = Stage2Pipeline()
    out = p.run(
        input_video=None,
        input_frames_dir=str(frames_dir),
        output_dir=str(out_dir),
        stage1_output_json=str(stage1_json),
        runner_name="dummy",
    )

    assert len(out["hazards"]["windows"]) >= 1
    w0 = out["hazards"]["windows"][0]
    assert w0["start_frame"] == 1
    assert w0["peak_frame"] == 3
    assert w0["end_frame"] == 6
    assert "stage1" in w0["notes"]
