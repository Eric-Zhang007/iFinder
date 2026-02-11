import os
import json
import numpy as np
import yaml
import dataclasses
from pathlib import Path
from tqdm import tqdm
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from autopilot_vqa.utils.logging import get_logger
from autopilot_vqa.utils.time import Timer
from autopilot_vqa.utils.math3d import compute_fov_intrinsics
from autopilot_vqa.utils.validation import get_config_hash
from autopilot_vqa.io.video_reader import VideoReader
from autopilot_vqa.io.frame_writer import write_frame
from autopilot_vqa.io.cache import save_calib_cache, load_calib_cache, generate_cache_key
from autopilot_vqa.calib.geocalib_runner import GeoCalibRunner
from autopilot_vqa.calib.undistort import compute_undistort_maps, remap_frame
from autopilot_vqa.ego.droidslam_runner import DroidSLAMRunner
from autopilot_vqa.ego.ego_motion import MotionCalculator
from autopilot_vqa.ego.temporal_grounding import TemporalGrounder
from autopilot_vqa.ego.ego_types import EgoPose
from autopilot_vqa.scene.vlm_image_runner import ImageVLMRunner
from autopilot_vqa.scene.vlm_video_runner import VideoVLMRunner

class Stage1Pipeline:
    def __init__(self, config_path: str = None):
        self.logger = get_logger()
        self.config = {}
        if config_path and os.path.exists(config_path):
            with open(config_path) as f:
                self.config = yaml.safe_load(f)
        else:
            default_path = (Path(__file__).resolve().parents[1] / "config" / "default.yaml")
            if default_path.exists():
                with open(default_path) as f:
                    self.config = yaml.safe_load(f)
        
        self.timer = Timer()

    def run(self, input_video: str, input_frames_dir: str, output_dir: str, 
            video_id: str = None, runners: dict = None):
        self.timer.start()
        self.logger.info("Starting Stage 1 Pipeline")
        
        runners = runners or {}
        geo_runner = runners.get("geocalib", GeoCalibRunner())
        droid_runner = runners.get("droidslam", DroidSLAMRunner())
        img_vlm_runner = runners.get("image_vlm", ImageVLMRunner())
        vid_vlm_runner = runners.get("video_vlm", VideoVLMRunner())

        if input_video:
            reader = VideoReader(input_video)
        elif input_frames_dir:
            reader = VideoReader(input_frames_dir)
        else:
            raise ValueError("No input provided")

        if not video_id:
            video_id = os.path.basename(input_video if input_video else input_frames_dir)
        
        os.makedirs(output_dir, exist_ok=True)
        undistort_dir = os.path.join(output_dir, "undistorted_frames")
        cache_dir = os.path.join(output_dir, "cache")
        os.makedirs(cache_dir, exist_ok=True)

        step_timers = {
            "step1_calib_undistort_sec": 0.0,
            "step2_scene_sec": 0.0,
            "step3_ego_sec": 0.0
        }

        def _validate_intrinsics(K: np.ndarray, width: int, height: int) -> bool:
            try:
                if K is None or K.shape != (3, 3):
                    return False
                fx, fy = float(K[0, 0]), float(K[1, 1])
                cx, cy = float(K[0, 2]), float(K[1, 2])
                if not np.isfinite([fx, fy, cx, cy]).all():
                    return False
                if fx <= 1e-3 or fy <= 1e-3:
                    return False
                if cx < 0 or cx > width or cy < 0 or cy > height:
                    return False
                return True
            except Exception:
                return False

        def _sample_indices(total_frames: int, desired: int, min_n: int, max_n: int) -> list[int]:
            if total_frames <= 0:
                return []
            k = int(np.clip(desired, min_n, max_n))
            k = min(k, total_frames)
            if k <= 1:
                return [0]
            idx = np.linspace(0, total_frames - 1, k).round().astype(int).tolist()
            idx = sorted(set(idx))
            return idx

        def _read_frames_by_paths(paths):
            import cv2
            out = []
            for p in paths:
                if p is None:
                    out.append(None)
                else:
                    out.append(cv2.imread(p))
            return out

        def _merge_static_context(outputs: list[dict]) -> dict:
            keys = ["weather", "lighting", "time_of_day", "road_type", "visibility"]
            merged = {}
            for k in keys:
                best = {"value": "unknown", "confidence": 0.0}
                for o in outputs:
                    ctx = o.get("static_context", {})
                    cand = ctx.get(k, None)
                    if isinstance(cand, dict) and float(cand.get("confidence", 0.0)) > float(best["confidence"]):
                        best = {"value": str(cand.get("value", "unknown")), "confidence": float(cand.get("confidence", 0.0))}
                merged[k] = best
            merged["notes"] = "Merged from multiple frames" if outputs else "No image VLM outputs"
            return merged

        def _merge_event_desc(img_outputs, vid_output):
            best_summary = {"value": "unknown", "confidence": 0.0}
            key_entities = []
            notes = ""
            if vid_output:
                ev = vid_output.get("event_description", {})
                summ = ev.get("summary", None)
                if isinstance(summ, dict):
                    best_summary = {"value": str(summ.get("value", "unknown")), "confidence": float(summ.get("confidence", 0.0))}
                key_entities = ev.get("key_entities", []) if isinstance(ev.get("key_entities", []), list) else []
                notes = str(ev.get("notes", ""))
            if best_summary["confidence"] <= 0.0 and img_outputs:
                for o in img_outputs:
                    ev = o.get("event_description", {})
                    summ = ev.get("summary", None)
                    if isinstance(summ, dict) and float(summ.get("confidence", 0.0)) > float(best_summary["confidence"]):
                        best_summary = {"value": str(summ.get("value", "unknown")), "confidence": float(summ.get("confidence", 0.0))}
                        key_entities = ev.get("key_entities", []) if isinstance(ev.get("key_entities", []), list) else []
                        notes = str(ev.get("notes", ""))
            return {"summary": best_summary, "key_entities": key_entities, "notes": notes}

        # Step 1: Calibration
        self.logger.info("Step 1: Calibration")
        step1_timer = Timer()
        step1_timer.start()

        total_frames = int(reader.total_frames)
        if total_frames <= 0:
            reader.close()
            raise ValueError("Input has zero frames")

        calib_cfg = self.config.get("calib", {})
        und_cfg = self.config.get("undistort", {})
        enable_cache = bool(und_cfg.get("enable_cache", True))

        sample_count = int(calib_cfg.get("sample_count", 20))
        min_sample = int(calib_cfg.get("min_sample_count", 8))
        max_sample = int(calib_cfg.get("max_sample_count", 40))
        indices = _sample_indices(total_frames, sample_count, min_sample, max_sample)

        cache_key = generate_cache_key(video_id, reader.width, reader.height, geo_runner.__class__.__name__)
        cache_path = os.path.join(cache_dir, f"{cache_key}.npz")
        cache_hit = False

        calib_used_indices = []
        calib_res = None
        K_raw = None
        K = None
        dist_coeffs = None
        map1 = None
        map2 = None
        new_K = None

        if enable_cache:
            cached = load_calib_cache(cache_path)
            if cached is not None and cached.get("new_K", None) is not None:
                cache_hit = True
                K_raw = cached["K"]
                dist_coeffs = cached["dist_coeffs"]
                map1 = cached["map1"]
                map2 = cached["map2"]
                new_K = cached["new_K"]
                calib_res = dataclasses.replace(
                    GeoCalibRunner().estimate([]),
                    K=K_raw,
                    dist_coeffs=dist_coeffs,
                    distortion_model="cached",
                    confidence=1.0,
                    reproj_error_px=None,
                    notes="Loaded calibration and undistort maps from cache"
                )
                self.logger.info(f"Calibration cache hit: {cache_path}")

        if not cache_hit:
            calib_frames = reader.read_frames(indices)
            for idx, fr in zip(indices, calib_frames):
                if fr is not None:
                    calib_used_indices.append(idx)
            valid_calib_frames = [f for f in calib_frames if f is not None]

            calib_res = geo_runner.estimate(valid_calib_frames)
            K_raw = calib_res.K
            dist_coeffs = calib_res.dist_coeffs

            if not _validate_intrinsics(K_raw, reader.width, reader.height):
                self.logger.warning("Invalid intrinsics from runner, using fallback K")
                K_raw = compute_fov_intrinsics(reader.width, reader.height, float(calib_cfg.get("fallback_fov_deg", 60.0)))
                dist_coeffs = np.zeros(5, dtype=np.float64)
                calib_res.confidence = 0.0
                calib_res.notes = (calib_res.notes + "; fallback intrinsics due to invalid K").strip("; ")

            map1, map2, new_K = compute_undistort_maps(reader.width, reader.height, K_raw, dist_coeffs)
            K = new_K

            if enable_cache:
                save_calib_cache(cache_path, K_raw, dist_coeffs, map1, map2, new_K)
                self.logger.info(f"Saved calibration cache: {cache_path}")
        else:
            K = new_K

        undistorted_paths = [None] * total_frames
        undistorted_frames_mem = [None] * total_frames
        
        self.logger.info("Undistorting frames...")
        out_ext = str(und_cfg.get("output_format", "jpg"))
        out_quality = int(und_cfg.get("jpeg_quality", 95))
        keep_in_mem = bool(droid_runner.is_available() or vid_vlm_runner.is_available())
        for i, frame in enumerate(tqdm(reader.get_all_frames_generator(), total=total_frames)):
            if i >= total_frames:
                break
            if frame is None:
                undistorted_frames_mem[i] = None
                continue
            undist = remap_frame(frame, map1, map2)
            p = write_frame(undist, undistort_dir, i, ext=out_ext, quality=out_quality)
            undistorted_paths[i] = p
            if keep_in_mem:
                undistorted_frames_mem[i] = undist

        step1_timer.stop()
        step_timers["step1_calib_undistort_sec"] = step1_timer.elapsed()

        # Step 3: Ego Motion
        self.logger.info("Step 3: Ego Motion")
        step3_timer = Timer()
        step3_timer.start()

        if droid_runner.is_available():
            frames_for_slam = undistorted_frames_mem
            if all(f is None for f in frames_for_slam):
                frames_for_slam = _read_frames_by_paths(undistorted_paths)
            poses_T_w_c = droid_runner.estimate_poses(frames_for_slam, new_K)
        else:
            poses_T_w_c = [None] * total_frames
        
        ego_poses = []
        valid_pose_count = 0
        for i, p in enumerate(poses_T_w_c):
            valid = p is not None
            if valid: valid_pose_count += 1
            ego_poses.append(EgoPose(
                frame_idx=i,
                timestamp_ms=int(i * 1000 / reader.fps),
                T=p if valid else np.eye(4),
                valid=valid
            ))

        motion_calc = MotionCalculator(self.config['ego'])
        motions = motion_calc.calculate(ego_poses, reader.fps)
        
        temp_grounder = TemporalGrounder(self.config['temporal_grounding'])
        events = temp_grounder.find_events(motions)
        step3_timer.stop()
        step_timers["step3_ego_sec"] = step3_timer.elapsed()

        # Step 2: Scene Understanding
        self.logger.info("Step 2: Scene Understanding")
        step2_timer = Timer()
        step2_timer.start()

        scan_indices = {0, max(0, total_frames // 2), max(0, total_frames - 1)}
        for e in events:
            if 0 <= e.peak_frame < total_frames:
                scan_indices.add(int(e.peak_frame))
        scan_indices = sorted(scan_indices)

        img_outputs = []
        for idx in scan_indices:
            frame = undistorted_frames_mem[idx]
            if frame is None and undistorted_paths[idx] is not None:
                import cv2
                frame = cv2.imread(undistorted_paths[idx])
            img_outputs.append(img_vlm_runner.infer(frame))

        vid_output = None
        if vid_vlm_runner.is_available():
            # provide a light sampled sequence to video VLM
            vid_idx = _sample_indices(total_frames, 24, 8, 40)
            vid_frames = []
            for idx in vid_idx:
                fr = undistorted_frames_mem[idx]
                if fr is None and undistorted_paths[idx] is not None:
                    import cv2
                    fr = cv2.imread(undistorted_paths[idx])
                if fr is not None:
                    vid_frames.append(fr)
            vid_output = vid_vlm_runner.infer(vid_frames, float(reader.fps))
        else:
            vid_output = vid_vlm_runner.infer([], float(reader.fps))

        scene_output = {
            "static_context": _merge_static_context(img_outputs),
            "event_description": _merge_event_desc(img_outputs, vid_output),
            "vlm_runtime": {
                "image_vlm": {"available": bool(img_vlm_runner.is_available()), "frames_used": scan_indices},
                "video_vlm": {"available": bool(vid_vlm_runner.is_available())}
            }
        }

        step2_timer.stop()
        step_timers["step2_scene_sec"] = step2_timer.elapsed()

        # Uncertainty
        valid_ratio = valid_pose_count / total_frames if total_frames > 0 else 0
        calib_conf = float(calib_res.confidence) if (calib_res and calib_res.confidence is not None) else 0.0

        w_cfg = self.config.get("uncertainty", {}).get("weights", {})
        w_calib = float(w_cfg.get("calibration", 0.3))
        w_scene = float(w_cfg.get("scene", 0.2))
        w_ego = float(w_cfg.get("ego", 0.5))
        w_sum = max(1e-6, (w_calib + w_scene + w_ego))

        calib_score = float(np.clip(1.0 - calib_conf, 0.0, 1.0))
        calib_level = "high" if calib_conf < 0.3 else ("medium" if calib_conf < 0.6 else "low")
        if calib_res and "fallback" in (calib_res.notes or "").lower():
            calib_score = max(calib_score, 0.9)
            calib_level = "high"

        ego_score = float(np.clip(1.0 - valid_ratio, 0.0, 1.0))
        ego_level = "high" if valid_ratio < 0.8 else ("medium" if valid_ratio < 0.9 else "low")

        scene_available = bool(img_vlm_runner.is_available() or vid_vlm_runner.is_available())
        scene_score = 0.2 if scene_available else 1.0
        scene_level = "low" if scene_available else "high"

        global_score = (w_calib * calib_score + w_scene * scene_score + w_ego * ego_score) / w_sum
        if global_score >= 0.7:
            global_level = "high"
        elif global_score >= 0.4:
            global_level = "medium"
        else:
            global_level = "low"

        reasons = []
        if calib_conf < 0.3:
            reasons.append("Low calibration confidence")
        if valid_ratio < 0.8:
            reasons.append("Low valid pose ratio")
        if not scene_available:
            reasons.append("Both image and video VLM unavailable")

        uncertainty = {
            "global": {"level": global_level, "score": float(global_score), "reasons": reasons},
            "modules": {
                "calibration": {
                    "level": calib_level,
                    "score": float(calib_score),
                    "signals": {
                        "confidence": float(calib_conf),
                        "cache_hit": bool(cache_hit),
                        "notes": str(calib_res.notes if calib_res else "")
                    }
                },
                "ego": {
                    "level": ego_level,
                    "score": float(ego_score),
                    "signals": {
                        "valid_pose_ratio": float(valid_ratio),
                        "frame_count": int(total_frames)
                    }
                },
                "scene": {
                    "level": scene_level,
                    "score": float(scene_score),
                    "signals": {
                        "image_vlm_available": bool(img_vlm_runner.is_available()),
                        "video_vlm_available": bool(vid_vlm_runner.is_available())
                    }
                }
            }
        }

        self.timer.stop()

        # Final JSON
        output_json = {
            "video_id": video_id,
            "input": {
                "source": input_video or input_frames_dir,
                "width": reader.width,
                "height": reader.height,
                "fps": reader.fps,
                "frame_count": total_frames
            },
            "calibration": {
                "image_size": {"width": reader.width, "height": reader.height},
                "distortion_model": calib_res.distortion_model,
                "K": (new_K if new_K is not None else K_raw).tolist(),
                "K_raw": (K_raw if K_raw is not None else (new_K if new_K is not None else np.eye(3))).tolist(),
                "dist_coeffs": dist_coeffs.tolist(),
                "calib_source_frames": {
                    "count": len(calib_used_indices) if calib_used_indices else len(indices),
                    "indices": calib_used_indices if calib_used_indices else indices
                },
                "quality": {
                    "confidence": calib_res.confidence,
                    "reproj_error_px": calib_res.reproj_error_px,
                    "notes": calib_res.notes
                },
                "cache": {"hit": bool(cache_hit), "path": cache_path}
            },
            "scene_understanding": scene_output,
            "ego_state": {
                "frame_count": total_frames,
                "fps": reader.fps,
                "pose_convention": {
                    "T_name": str(self.config.get("ego", {}).get("pose_convention", "T_w_c")),
                    "axis": {"x": "right", "y": "down", "z": "forward"},
                    "yaw_definition": "rotation_about_gravity_axis"
                },
                "poses": [dataclasses.asdict(p) for p in ego_poses],
                "motion": [dataclasses.asdict(m) for m in motions],
                "summary": {
                    "valid_pose_ratio": valid_ratio,
                    "notes": "Generated by DroidSLAMRunner"
                }
            },
            "temporal_events": {
                "candidates": [dataclasses.asdict(e) for e in events],
                "params": self.config['temporal_grounding']
            },
            "uncertainty": uncertainty,
            "runtime": {
                "total_time_sec": self.timer.elapsed(),
                "device": "cuda" if "cuda" in str(getattr(droid_runner, "device", "cpu")) else "cpu",
                **step_timers
            },
            "version": {
                "config_sha1": get_config_hash(self.config)
            }
        }
        
        # Serialize numpy arrays
        def default_serializer(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        with open(os.path.join(output_dir, "stage1_output.json"), "w") as f:
            json.dump(output_json, f, default=default_serializer, indent=2)
            
        reader.close()
        self.logger.info("Pipeline finished.")
        return output_json
    
if __name__ == "__main__":
    import cv2
    import shutil
    
    # --- 1. 准备测试环境 ---
    dummy_video_name = "test_dummy_input.mp4"
    output_dir = "test_output_result"
    
    # 如果存在旧的输出，先清理掉，保持环境干净
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    print(f"[Test] Generating dummy video: {dummy_video_name}...")
    
    # --- 2. 生成一个模拟视频 ---
    # 我们生成一个简单的黑色背景，上面有一个移动的绿色方块
    # 这样 DroidSLAMRunner (即使是 mock 的) 和 MotionCalculator 就有数据可算
    width, height = 640, 480
    fps = 30
    duration_sec = 2  # 生成2秒视频
    total_frames = fps * duration_sec
    
    # 初始化视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(dummy_video_name, fourcc, fps, (width, height))
    
    for i in range(total_frames):
        # 创建黑底
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # 画一个移动的方块 (模拟运动)
        x_pos = int((i * 5) % width)
        cv2.rectangle(frame, (x_pos, 200), (x_pos + 50, 250), (0, 255, 0), -1)
        out.write(frame)
    
    out.release()
    print("[Test] Dummy video created.")

    # --- 3. 注入缺省配置 (防止找不到 default.yaml 报错) ---
    # 由于我们是单文件运行，可能没有 config/default.yaml 文件
    # 我们手动构造一个配置字典
    minimal_config = {
        'calib': {'sample_count': 10, 'min_sample_count': 5, 'max_sample_count': 20, 'fallback_fov_deg': 60.0},
        'undistort': {'output_format': 'jpg', 'jpeg_quality': 90, 'enable_cache': False},
        'ego': {
            'pose_convention': 'T_w_c', 
            'yaw_axis': 'y',
            'turn_yaw_rate_threshold_rps': 0.15,
            'moving_speed_threshold_rsu': 0.02,
            'smoothing': {'window': 5}
        },
        'temporal_grounding': {
            'w1_jerk': 0.4, 'w2_yaw_rate': 0.3, 'w3_speed_drop': 0.3, 
            'high_th': 2.0, 'low_th': 1.0
        },
        'uncertainty': {'weights': {'calibration': 0.3, 'scene': 0.2, 'ego': 0.5}}
    }

    try:
        # --- 4. 初始化 Pipeline ---
        
        print("[Test] Initializing Pipeline...")
        pipeline = Stage1Pipeline()
        
        # 强制覆盖配置，确保即使没有yaml文件也能运行
        if not pipeline.config: 
            print("[Test] No config file found, injecting manual config...")
            pipeline.config = minimal_config
        else:
            # 即使读到了文件，防止缺少字段，也可以合并一下(此处简单处理直接用读取的)
            pass
        # 修改 run_stage1.py 或测试脚本中的 runner 初始化逻辑
        from autopilot_vqa.calib.geocalib_runner import GeoCalibRunner

        # 假设权重文件在以下路径
        geocalib_weight = "path/to/geocalib_weights.pth" 
        geo_runner = GeoCalibRunner(model_path=geocalib_weight)

        # 在 pipeline.run 中通过 runners 注入
        result = pipeline.run(
            input_video=dummy_video_name,
            input_frames_dir=None,
            output_dir=output_dir,
            runners={"geocalib": geo_runner}
        )

        # --- 5. 运行 Pipeline ---
        print("[Test] Running Pipeline...")
        result = pipeline.run(
            input_video=dummy_video_name,
            input_frames_dir=None,
            output_dir=output_dir,
            video_id="test_run_001"
        )

        # --- 6. 打印结果摘要 ---
        print("\n" + "="*30)
        print("EXECUTION SUCCESS")
        print("="*30)
        print(f"Video ID: {result['video_id']}")
        print(f"Total Frames: {result['input']['frame_count']}")
        print(f"Uncertainty Global Score: {result['uncertainty']['global']['score']}")
        print(f"Output saved to: {os.path.abspath(output_dir)}")
        
        # 验证输出文件是否存在
        json_path = os.path.join(output_dir, "stage1_output.json")
        if os.path.exists(json_path):
            print(f"JSON output found: {json_path}")
        
    except Exception as e:
        print(f"\n[Test] Execution Failed: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # 清理生成的临时视频文件
        if os.path.exists(dummy_video_name):
            os.remove(dummy_video_name)
            print("[Test] Cleaned up temporary video file.")