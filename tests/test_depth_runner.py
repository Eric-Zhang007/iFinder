import numpy as np

from autopilot_vqa.depth.deimv2_runner import DEIMv2Runner


def test_deimv2_runner_unavailable_without_model_path():
    runner = DEIMv2Runner(config={"model_path": None})
    assert runner.is_available() is False
    assert runner.estimate_depth(np.zeros((8, 8, 3), dtype=np.uint8)) is None
    reason = runner.get_unavailable_reason()
    assert isinstance(reason, str)
    assert "model_path" in reason


def test_deimv2_runner_batch_estimate_graceful():
    runner = DEIMv2Runner(config={"model_path": None})
    frames = [np.zeros((4, 4, 3), dtype=np.uint8), np.zeros((4, 4, 3), dtype=np.uint8)]
    out = runner.estimate_depth_batch(frames)
    assert out == [None, None]
