import cv2
import os
import numpy as np

def write_frame(frame: np.ndarray, output_dir: str, frame_idx: int, ext: str = "jpg", quality: int = 95):
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{frame_idx:06d}.{ext}"
    path = os.path.join(output_dir, filename)
    
    if ext == "jpg":
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    elif ext == "png":
        cv2.imwrite(path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    else:
        cv2.imwrite(path, frame)
    return path