import numpy as np
import sys
import os
from typing import Any

try:
    import torch  # type: ignore
except Exception:
    torch = None
from .calib_types import CalibResult
from autopilot_vqa.utils.logging import get_logger

class GeoCalibRunner:
    def __init__(self, model_path: str = None, device: str = "cuda", extra: dict = None):
        self.logger = get_logger()
        self.device = "cpu"
        if torch is not None:
            self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self._available = False
        self.model: Any = None

        if torch is None:
            self.logger.warning("Torch is not installed. GeoCalibRunner disabled.")
            return

        current_dir = os.path.dirname(os.path.abspath(__file__))
        geocalib_path = os.path.abspath(os.path.join(current_dir, "../../GeoCalib"))
        
        if geocalib_path not in sys.path:
            sys.path.append(geocalib_path)

        try:
            from geocalib import GeoCalib
            self.model = GeoCalib()
            if self.model_path and os.path.exists(self.model_path):
                state_dict = torch.load(self.model_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()
            self._available = True
            self.logger.info("GeoCalib model loaded successfully.")
        except Exception as e:
            self.logger.error(f"Failed to load GeoCalib: {e}")

    def is_available(self) -> bool:
        return self._available

    def estimate(self, bgr_frames: list[np.ndarray]) -> CalibResult:
        if not self._available or not bgr_frames:
            return CalibResult(
                K=np.eye(3),
                dist_coeffs=np.zeros(5),
                distortion_model="none",
                confidence=0.0,
                reproj_error_px=None,
                notes="GeoCalib unavailable"
            )

        all_K = []
        confidences = []

        with torch.no_grad():
            for frame in bgr_frames:
                try:
                    rgb = frame[:, :, ::-1].copy()
                    img_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
                    img_tensor = img_tensor.unsqueeze(0).to(self.device)
                    
                    # 1. 改用 calibrate 接口
                    pred = self.model.calibrate(img_tensor) 
                    
                    # 2. 解析相机对象中的 K
                    if 'camera' in pred:
                        cam = pred['camera']
                        # 兼容处理：有些版本是属性 .K，有些是方法 .get_K()
                        if hasattr(cam, 'get_K'):
                            k_mat = cam.get_K()
                        else:
                            k_mat = cam.K
                            
                        # 确保转为 numpy
                        if torch.is_tensor(k_mat):
                            k_mat = k_mat.cpu().numpy()
                        
                        all_K.append(k_mat.squeeze())
                        
                    # 3. 提取置信度
                    if 'conf' in pred:
                        confidences.append(float(pred['conf'].cpu().item()))
                    else:
                        confidences.append(1.0)

                except Exception as e:
                    self.logger.warning(f"Frame calibration failed: {e}")

        if not all_K:
            return CalibResult(
                K=np.eye(3),
                dist_coeffs=np.zeros(5),
                distortion_model="none",
                confidence=0.0,
                reproj_error_px=None,
                notes="All frames failed GeoCalib inference"
            )

        # 聚合结果
        final_K = np.median(np.stack(all_K), axis=0)
        avg_conf = np.mean(confidences)

        return CalibResult(
            K=final_K,
            dist_coeffs=np.zeros(5),
            distortion_model="pinhole",
            confidence=avg_conf,
            reproj_error_px=None,
            notes="Successfully estimated using GeoCalib"
        )
