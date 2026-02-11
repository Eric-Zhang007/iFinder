import cv2
import numpy as np
from .calib_types import CalibResult

def compute_undistort_maps(width: int, height: int, K: np.ndarray, dist_coeffs: np.ndarray):
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist_coeffs, (width, height), 1, (width, height))
    map1, map2 = cv2.initUndistortRectifyMap(K, dist_coeffs, None, new_K, (width, height), cv2.CV_16SC2)
    return map1, map2, new_K

def remap_frame(frame: np.ndarray, map1: np.ndarray, map2: np.ndarray) -> np.ndarray:
    return cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)