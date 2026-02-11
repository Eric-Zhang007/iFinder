import json

import cv2
import numpy as np

from autopilot_vqa.calib.calib_types import CalibResult
from autopilot_vqa.ego.ego_types import TemporalEvent
from autopilot_vqa.pipeline import stage1 as stage1_module
from autopilot_vqa.pipeline.stage1 import Stage1Pipeline
from autopilot_vqa.scene.vlm_image_runner import ImageVLMRunner
from autopilot_vqa.scene.vlm_video_runner import VideoVLMRunner


def _write_dummy_frames(frames_dir, count=8, width=64, height=48):
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(frame, str(i), (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(str(frames_dir / f"{i:06d}.jpg"), frame)


class _FakeGeoRunner:
    def estimate(self, bgr_frames):
        return CalibResult(
            K=np.array([[50.0, 0.0, 32.0], [0.0, 50.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64),
            dist_coeffs=np.zeros(5, dtype=np.float64),
            distortion_model="pinhole",
            confidence=0.9,
            reproj_error_px=None,
            notes="fake",
        )


class _FakeDroidRunner:
    def __init__(self):
        self.device = "cpu"

    def is_available(self):
        return False

    def estimate_poses(self, bgr_frames, intrinsics):
        return [None] * len(bgr_frames)


class _FakeImageRunner:
    def is_available(self):
        return True

    def infer(self, bgr_frame):
        return {
            "static_context": {
                "weather": {"value": "clear", "confidence": 0.5},
                "lighting": {"value": "daytime", "confidence": 0.5},
                "time_of_day": {"value": "afternoon", "confidence": 0.5},
                "road_type": {"value": "urban", "confidence": 0.5},
                "visibility": {"value": "good", "confidence": 0.5},
                "notes": "ok",
            },
            "event_description": {
                "summary": {"value": "normal_driving", "confidence": 0.5},
                "key_entities": ["car"],
                "notes": "ok",
            },
        }


class _FakeVideoRunner:
    def __init__(self):
        self.called_with_frames = []

    def is_available(self):
        return True

    def infer(self, bgr_frames, fps):
        self.called_with_frames.append(len(bgr_frames))
        return {
            "event_description": {
                "summary": {"value": "unknown", "confidence": 0.0},
                "key_entities": [],
                "notes": "unavailable",
            }
        }


def test_image_vlm_runner_sanitizes_candidates_and_confidence():
    def plugin(_frame, _prompt):
        return {
            "static_context": {
                "weather": {"value": "sunny", "confidence": 0.95},
                "lighting": {"value": "daytime", "confidence": 0.7},
                "time_of_day": {"value": "morning", "confidence": 0.8},
                "road_type": {"value": "urban", "confidence": 0.6},
                "visibility": {"value": "great", "confidence": 0.9},
            },
            "event_description": {
                "summary": {"value": "u_turn", "confidence": 0.8},
                "key_entities": ["car", "dog"],
            },
        }

    runner = ImageVLMRunner(plugin=plugin)
    out = runner.infer(np.zeros((8, 8, 3), dtype=np.uint8))

    assert out["static_context"]["weather"]["value"] == "unknown"
    assert out["static_context"]["weather"]["confidence"] <= 0.2
    assert out["static_context"]["visibility"]["value"] == "unknown"
    assert out["static_context"]["visibility"]["confidence"] <= 0.2

    assert out["event_description"]["summary"]["value"] == "unknown"
    assert out["event_description"]["summary"]["confidence"] <= 0.2
    assert out["event_description"]["key_entities"] == ["car", "unknown"]


def test_video_vlm_runner_accepts_strict_json_string():
    def plugin(_frames, _fps):
        return json.dumps(
            {
                "summary": {"value": "turning", "confidence": 0.9},
                "key_entities": ["car", "pedestrian"],
                "notes": "ok",
            }
        )

    runner = VideoVLMRunner(plugin=plugin)
    out = runner.infer([], 30.0)
    assert out["event_description"]["summary"]["value"] == "turning"
    assert out["event_description"]["key_entities"] == ["car", "pedestrian"]


def test_video_vlm_runner_accepts_dict_payload():
    def plugin(_frames, _fps):
        return {
            "summary": {"value": "braking", "confidence": 0.7},
            "key_entities": ["car"],
            "notes": "dict payload",
        }

    runner = VideoVLMRunner(plugin=plugin)
    out = runner.infer([np.zeros((8, 8, 3), dtype=np.uint8)], 24.0)
    assert out["event_description"]["summary"]["value"] == "braking"
    assert out["event_description"]["key_entities"] == ["car"]


def test_video_vlm_runner_invalid_json_fallbacks_to_unknown():
    def plugin(_frames, _fps):
        return "{this-is-not-json}"

    runner = VideoVLMRunner(plugin=plugin)
    out = runner.infer([np.zeros((8, 8, 3), dtype=np.uint8)], 24.0)
    assert out["event_description"]["summary"]["value"] == "unknown"
    assert out["event_description"]["summary"]["confidence"] <= 0.2


def test_image_vlm_runner_unknown_confidence_is_capped_and_missing_fields_filled():
    def plugin(_frame, _prompt):
        return {
            "static_context": {
                "weather": {"value": "unknown", "confidence": 0.9},
            }
        }

    runner = ImageVLMRunner(plugin=plugin)
    out = runner.infer(np.zeros((8, 8, 3), dtype=np.uint8))

    assert out["static_context"]["weather"]["value"] == "unknown"
    assert out["static_context"]["weather"]["confidence"] <= 0.2
    assert out["static_context"]["lighting"]["value"] == "unknown"
    assert out["static_context"]["time_of_day"]["value"] == "unknown"
    assert out["static_context"]["road_type"]["value"] == "unknown"
    assert out["static_context"]["visibility"]["value"] == "unknown"
    assert out["event_description"]["summary"]["value"] == "unknown"
    assert out["event_description"]["key_entities"] == []


def test_stage1_uses_temporal_event_windows_for_step2_indices(tmp_path, monkeypatch):
    frames_dir = tmp_path / "frames"
    output_dir = tmp_path / "out"
    _write_dummy_frames(frames_dir, count=8)

    class _FakeTemporalGrounder:
        def __init__(self, _cfg):
            pass

        def find_events(self, _motions):
            return [
                TemporalEvent(
                    event_id="evt_0",
                    start_frame=1,
                    peak_frame=3,
                    end_frame=6,
                    scores={"saliency": 1.0},
                    confidence=0.8,
                    notes="fake",
                )
            ]

    monkeypatch.setattr(stage1_module, "TemporalGrounder", _FakeTemporalGrounder)

    p = Stage1Pipeline()
    p.config.setdefault("scene", {}).setdefault("video_vlm", {})
    p.config["scene"]["video_vlm"]["min_frames"] = 2
    p.config["scene"]["video_vlm"]["max_frames"] = 16
    fake_video = _FakeVideoRunner()
    out = p.run(
        input_video=None,
        input_frames_dir=str(frames_dir),
        output_dir=str(output_dir),
        runners={
            "geocalib": _FakeGeoRunner(),
            "droidslam": _FakeDroidRunner(),
            "image_vlm": _FakeImageRunner(),
            "video_vlm": fake_video,
        },
    )

    used = out["scene_understanding"]["vlm_runtime"]["image_vlm"]["frames_used"]
    assert 1 in used
    assert 3 in used
    assert 6 in used
    assert fake_video.called_with_frames[0] >= 2
    assert out["scene_understanding"]["vlm_runtime"]["video_vlm"]["called"] is True

    # schema stability for scene_understanding top-level fields
    assert set(out["scene_understanding"].keys()) == {"static_context", "event_description", "vlm_runtime"}


def test_stage1_video_vlm_min_frames_guard(tmp_path):
    frames_dir = tmp_path / "frames_short"
    output_dir = tmp_path / "out_short"
    _write_dummy_frames(frames_dir, count=1)

    class _RecordingVideoRunner:
        def __init__(self):
            self.calls = 0

        def is_available(self):
            return True

        def infer(self, bgr_frames, fps):
            self.calls += 1
            return {
                "event_description": {
                    "summary": {"value": "turning", "confidence": 0.8},
                    "key_entities": ["car"],
                    "notes": "should not be called for 1 frame",
                }
            }

    p = Stage1Pipeline()
    p.config.setdefault("scene", {}).setdefault("video_vlm", {})
    p.config["scene"]["video_vlm"]["min_frames"] = 2
    p.config["scene"]["video_vlm"]["max_frames"] = 8

    rec = _RecordingVideoRunner()
    out = p.run(
        input_video=None,
        input_frames_dir=str(frames_dir),
        output_dir=str(output_dir),
        runners={
            "geocalib": _FakeGeoRunner(),
            "droidslam": _FakeDroidRunner(),
            "image_vlm": _FakeImageRunner(),
            "video_vlm": rec,
        },
    )

    assert rec.calls == 0
    assert out["scene_understanding"]["vlm_runtime"]["video_vlm"]["frames_used_count"] == 1
    assert out["scene_understanding"]["vlm_runtime"]["video_vlm"]["called"] is False
