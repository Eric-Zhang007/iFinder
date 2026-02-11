import cv2
import numpy as np

from autopilot_vqa.pipeline.stage2 import Stage2Pipeline


def _write_frames(frames_dir, count=10, width=96, height=64):
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(frame, f"{i}", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(str(frames_dir / f"{i:06d}.jpg"), frame)


def test_dummy_track_ids_consistent_and_bbox_predictable(tmp_path):
    frames_dir = tmp_path / "frames"
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    _write_frames(frames_dir)

    p = Stage2Pipeline()
    res1 = p.run(
        input_video=None,
        input_frames_dir=str(frames_dir),
        output_dir=str(out1),
        runner_name="dummy",
        video_id="dummy_consistency",
    )
    res2 = p.run(
        input_video=None,
        input_frames_dir=str(frames_dir),
        output_dir=str(out2),
        runner_name="dummy",
        video_id="dummy_consistency",
    )

    ids1 = [t["track_id"] for t in res1["tracks"]]
    ids2 = [t["track_id"] for t in res2["tracks"]]
    assert ids1 == ids2

    # Track bboxes are deterministic with fixed config seed.
    for t1, t2 in zip(res1["tracks"], res2["tracks"]):
        b1 = [f["bbox_xyxy"] for f in t1["frames"]]
        b2 = [f["bbox_xyxy"] for f in t2["frames"]]
        assert b1 == b2

    # Ensure motion is present (bbox changes over time for at least one track).
    moving = False
    for t in res1["tracks"]:
        xs = [f["bbox_xyxy"][0] for f in t["frames"] if f["bbox_xyxy"] is not None]
        if len(xs) >= 2 and any(abs(xs[i] - xs[i - 1]) > 0 for i in range(1, len(xs))):
            moving = True
            break
    assert moving
