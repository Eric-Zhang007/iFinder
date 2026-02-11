import numpy as np
import os
import hashlib

def generate_cache_key(video_id: str, width: int, height: int, runner_name: str) -> str:
    raw = f"{video_id}_{width}_{height}_{runner_name}"
    return hashlib.md5(raw.encode()).hexdigest()

def save_calib_cache(path: str, K: np.ndarray, dist_coeffs: np.ndarray, map1: np.ndarray, map2: np.ndarray, new_K: np.ndarray):
    np.savez_compressed(path, K=K, dist_coeffs=dist_coeffs, map1=map1, map2=map2, new_K=new_K)

def load_calib_cache(path: str):
    if not os.path.exists(path):
        return None
    try:
        data = np.load(path)
        return {
            'K': data['K'],
            'dist_coeffs': data['dist_coeffs'],
            'map1': data['map1'],
            'map2': data['map2'],
            'new_K': data['new_K'] if 'new_K' in data.files else None
        }
    except:
        return None