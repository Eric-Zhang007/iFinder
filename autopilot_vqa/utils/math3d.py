import numpy as np

def wrap_to_pi(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi

def rotation_matrix_to_yaw(R, axis='y'):
    if axis == 'y':
        return np.arctan2(R[0, 2], R[2, 2])
    elif axis == 'z':
        return np.arctan2(R[1, 0], R[0, 0])
    elif axis == 'x':
        return np.arctan2(R[1, 2], R[1, 1])
    return 0.0

def inverse_transformation(T):
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv

def compute_fov_intrinsics(width, height, fov_deg):
    f = (width / 2) / np.tan(np.deg2rad(fov_deg / 2))
    K = np.eye(3)
    K[0, 0] = f
    K[1, 1] = f
    K[0, 2] = width / 2
    K[1, 2] = height / 2
    return K