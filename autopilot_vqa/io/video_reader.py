import cv2
import os
import numpy as np
from pathlib import Path

class VideoReader:
    def __init__(self, source_path: str):
        self.source_path = source_path
        self.is_video_file = os.path.isfile(source_path) and not source_path.endswith('/')
        self.frame_paths = []
        self.cap = None
        self.fps = 30.0
        self.total_frames = 0
        self.width = 0
        self.height = 0
        
        self._init_source()

    def _init_source(self):
        if self.is_video_file:
            self.cap = cv2.VideoCapture(self.source_path)
            if not self.cap.isOpened():
                raise IOError(f"Cannot open video: {self.source_path}")
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        else:
            exts = {'.jpg', '.jpeg', '.png', '.bmp'}
            self.frame_paths = sorted([
                str(p) for p in Path(self.source_path).iterdir() 
                if p.suffix.lower() in exts
            ])
            if not self.frame_paths:
                raise IOError(f"No frames found in {self.source_path}")
            self.total_frames = len(self.frame_paths)
            sample = cv2.imread(self.frame_paths[0])
            if sample is None:
                 raise IOError(f"Cannot read first frame: {self.frame_paths[0]}")
            self.height, self.width = sample.shape[:2]
            self.fps = 30.0

    def read_frames(self, indices: list[int] = None):
        if indices is None:
            indices = range(self.total_frames)
        
        frames = []
        if self.is_video_file:
            for idx in indices:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = self.cap.read()
                if ret:
                    frames.append(frame)
                else:
                    frames.append(None)
        else:
            for idx in indices:
                if 0 <= idx < len(self.frame_paths):
                    frames.append(cv2.imread(self.frame_paths[idx]))
                else:
                    frames.append(None)
        return frames

    def get_all_frames_generator(self):
        if self.is_video_file:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                yield frame
        else:
            for p in self.frame_paths:
                yield cv2.imread(p)

    def close(self):
        if self.cap:
            self.cap.release()