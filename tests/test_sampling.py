from autopilot_vqa.utils.sampling import build_frame_indices


def test_sampling_empty_windows_global_stride():
    out = build_frame_indices(
        frame_count=10,
        fps=30.0,
        base_stride=3,
        max_frames=20,
        windows=None,
    )
    assert out == [0, 3, 6, 9]


def test_sampling_windows_out_of_bounds_and_neighbors():
    windows = [{"start_frame": -10, "peak_frame": 100, "end_frame": 5}]
    out = build_frame_indices(
        frame_count=8,
        fps=30.0,
        base_stride=5,
        max_frames=50,
        windows=windows,
        include_neighbors=True,
        neighbor_radius=2,
    )
    assert all(0 <= i < 8 for i in out)
    assert 0 in out
    assert 5 in out
    assert 7 in out


def test_sampling_short_video_dedup_indices():
    windows = [{"start_frame": 0, "peak_frame": 0, "end_frame": 0}]
    out = build_frame_indices(
        frame_count=1,
        fps=30.0,
        base_stride=5,
        max_frames=10,
        windows=windows,
        include_neighbors=True,
        neighbor_radius=3,
    )
    assert out == [0]


def test_sampling_max_frames_truncation():
    windows = [{"start_frame": 5, "peak_frame": 6, "end_frame": 7}]
    out = build_frame_indices(
        frame_count=100,
        fps=30.0,
        base_stride=1,
        max_frames=10,
        windows=windows,
        include_neighbors=True,
        neighbor_radius=2,
    )
    assert len(out) <= 10
    assert out == sorted(set(out))
