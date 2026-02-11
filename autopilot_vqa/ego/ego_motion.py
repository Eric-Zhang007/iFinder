import numpy as np
from .ego_types import EgoPose, EgoMotion
from autopilot_vqa.utils.math3d import wrap_to_pi, rotation_matrix_to_yaw

class MotionCalculator:
    def __init__(self, config: dict):
        self.config = config
        self.smooth_window = config['smoothing']['window']
    
    def calculate(self, poses: list[EgoPose], fps: float) -> list[EgoMotion]:
        motions = []
        n = len(poses)
        
        raw_yaw = [None] * n
        raw_trans = [None] * n
        dt_list = [1.0 / fps] * n
        
        for i in range(n):
            if not poses[i].valid:
                continue
            T = poses[i].T
            raw_yaw[i] = float(rotation_matrix_to_yaw(T[:3, :3], axis=self.config.get('yaw_axis', 'y')))
            raw_trans[i] = T[:3, 3].astype(np.float64)
            if i > 0:
                dt = (poses[i].timestamp_ms - poses[i-1].timestamp_ms) / 1000.0
                if dt <= 0:
                    dt = 1.0 / fps
                dt_list[i] = float(dt)

        delta_yaws = [None] * n
        yaw_rates = [None] * n
        speeds = [None] * n
        accels = [None] * n
        jerks = [None] * n

        for i in range(1, n):
            if poses[i].valid and poses[i-1].valid:
                if raw_trans[i] is not None and raw_trans[i-1] is not None:
                    disp = float(np.linalg.norm(raw_trans[i] - raw_trans[i-1]))
                    speeds[i] = disp / dt_list[i]
                if raw_yaw[i] is not None and raw_yaw[i-1] is not None:
                    dy = float(wrap_to_pi(raw_yaw[i] - raw_yaw[i-1]))
                    delta_yaws[i] = dy
                    yaw_rates[i] = dy / dt_list[i]

        speeds = self._smooth_ignore_nan(speeds)
        yaw_rates = self._smooth_ignore_nan(yaw_rates)

        for i in range(1, n):
            if speeds[i] is not None and speeds[i-1] is not None:
                accels[i] = (speeds[i] - speeds[i-1]) / dt_list[i]
        accels = self._smooth_ignore_nan(accels)

        for i in range(1, n):
            if accels[i] is not None and accels[i-1] is not None:
                jerks[i] = (accels[i] - accels[i-1]) / dt_list[i]
        jerks = self._smooth_ignore_nan(jerks)

        for i in range(n):
            pose_valid = poses[i].valid
            deriv_valid = (i > 0 and poses[i].valid and poses[i-1].valid)

            yaw_i = raw_yaw[i] if pose_valid else None
            dy_i = delta_yaws[i] if deriv_valid else None
            yaw_rate_i = yaw_rates[i] if deriv_valid else None
            speed_i = speeds[i] if deriv_valid else None
            accel_i = accels[i] if deriv_valid else None
            jerk_i = jerks[i] if deriv_valid else None

            straight_or_turn = "unknown"
            moving_or_stopped = "unknown"
            quality_conf = 0.0
            quality_notes = ""

            if pose_valid:
                quality_conf = 1.0 if deriv_valid else 0.6
                quality_notes = "" if deriv_valid else "Pose valid but derivative undefined due to invalid previous pose"

            if yaw_rate_i is not None:
                is_turn = abs(yaw_rate_i) > self.config['turn_yaw_rate_threshold_rps']
                straight_or_turn = "turn" if is_turn else "straight"
            if speed_i is not None:
                is_moving = speed_i > self.config['moving_speed_threshold_rsu']
                moving_or_stopped = "moving" if is_moving else "stopped"
            
            m = EgoMotion(
                frame_idx=poses[i].frame_idx,
                timestamp_ms=poses[i].timestamp_ms,
                yaw_rad=yaw_i,
                delta_yaw_rad=dy_i,
                yaw_rate_rps=yaw_rate_i,
                speed_rsu=speed_i,
                accel_rsu2=accel_i,
                jerk_rsu3=jerk_i,
                straight_or_turn=straight_or_turn,
                moving_or_stopped=moving_or_stopped,
                quality_confidence=quality_conf,
                quality_notes=quality_notes if pose_valid else "Invalid pose"
            )
            motions.append(m)
            
        return motions

    def _smooth_ignore_nan(self, data):
        arr = np.array([np.nan if v is None else float(v) for v in data], dtype=np.float64)
        window = self.smooth_window
        if window <= 1:
            return [None if np.isnan(x) else float(x) for x in arr.tolist()]
        if window % 2 == 0:
            window += 1
        pad_size = window // 2
        padded = np.pad(arr, (pad_size, pad_size), mode='edge')

        kernel = np.ones(window, dtype=np.float64)
        valid_mask = np.isfinite(padded).astype(np.float64)
        padded_filled = np.nan_to_num(padded, nan=0.0)

        num = np.convolve(padded_filled, kernel, mode='valid')
        den = np.convolve(valid_mask, kernel, mode='valid')
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.where(den > 0, num / den, np.nan)
        return [None if np.isnan(x) else float(x) for x in out.tolist()]