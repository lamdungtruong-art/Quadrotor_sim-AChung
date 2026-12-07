
import numpy as np

def normalize_quaternion(q: np.ndarray) -> np.ndarray:
    """Chuẩn hóa quaternion scalar-first [q0, q1, q2, q3]."""
    norm_q = np.linalg.norm(q)

    if norm_q < 1e-12:
        raise ValueError("Quaternion norm must be non-zero.")

    return q / norm_q

def euler_to_quaternion(phi, theta, psi):
    """
    Convert Euler angles (ZYX) to scalar-first quaternion.

    Angles are in radians.
    Rotation: Body -> NED.
    """

    cr = np.cos(phi / 2)
    sr = np.sin(phi / 2)

    cp = np.cos(theta / 2)
    sp = np.sin(theta / 2)

    cy = np.cos(psi / 2)
    sy = np.sin(psi / 2)

    q = np.array([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy
    ])

    return normalize_quaternion(q)


def quaternion_to_euler(q):
    """Convert scalar-first quaternion to Euler ZYX."""

    q0, q1, q2, q3 = normalize_quaternion(q)

    phi = np.arctan2(
        2*(q0*q1 + q2*q3),
        1 - 2*(q1**2 + q2**2)
    )

    sin_theta = 2*(q0*q2 - q3*q1)
    theta = np.arcsin(np.clip(sin_theta, -1.0, 1.0))

    psi = np.arctan2(
        2*(q0*q3 + q1*q2),
        1 - 2*(q2**2 + q3**2)
    )

    return np.array([phi, theta, psi])

def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions in [w, x, y, z] format."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])

def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Tính quaternion liên hợp q* = [w, -x, -y, -z] của quaternion đơn vị."""
    q0, q1, q2, q3 = normalize_quaternion(q)
    return np.array([q0, -q1, -q2, -q3])

def rotate_vector_by_quat(r: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Xoay vector r bằng quaternion đơn vị q dùng công thức vector hóa."""
    w, x, y, z = q / np.linalg.norm(q)
    u = np.array([x, y, z])
    t = 2.0 * np.cross(u, r)
    return r + w * t + np.cross(u, t)

def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """
    Rotation matrix từ Body frame sang NED frame.

    Quaternion convention:
        q = [q0, q1, q2, q3]
        q0: scalar part
        q1, q2, q3: vector part

    """
    q0, q1, q2, q3 = normalize_quaternion(q)

    R_b2e = np.array([
        [
            1 - 2*(q2**2 + q3**2),
            2*(q1*q2 - q0*q3),
            2*(q1*q3 + q0*q2)
        ],
        [
            2*(q1*q2 + q0*q3),
            1 - 2*(q1**2 + q3**2),
            2*(q2*q3 - q0*q1)
        ],
        [
            2*(q1*q3 - q0*q2),
            2*(q2*q3 + q0*q1),
            1 - 2*(q1**2 + q2**2)
        ]
    ])

    return R_b2e

def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Chuyển ma trận quay 3x3 sang quaternion đơn vị [w, x, y, z]."""
    tr = np.trace(R)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)