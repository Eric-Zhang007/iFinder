import sys
import os
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from autopilot_vqa.ego.ego_motion import MotionCalculator
from autopilot_vqa.ego.ego_types import EgoPose

def test_linear_motion():
    config = {
        'smoothing': {'window': 1},
        'yaw_axis': 'y',
        'turn_yaw_rate_threshold_rps': 0.1,
        'moving_speed_threshold_rsu': 0.01
    }
    calc = MotionCalculator(config)
    
    poses = []
    for i in range(10):
        T = np.eye(4)
        T[2, 3] = i * 1.0 # 1 meter per frame forward
        poses.append(EgoPose(i, i*100, T, True)) # 10 fps
        
    motions = calc.calculate(poses, fps=10.0)
    
    # speed = dist/dt = 1.0 / 0.1 = 10.0
    assert abs(motions[5].speed_rsu - 10.0) < 0.1
    assert motions[5].moving_or_stopped == "moving"
    print("test_linear_motion passed")

if __name__ == "__main__":
    test_linear_motion()