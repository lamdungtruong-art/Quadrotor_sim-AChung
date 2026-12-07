import numpy as np


def quadrotor_dynamics(state: np.ndarray, u_motors: np.ndarray, params: dict) -> np.ndarray:
    """
    Mô hình động lực học phi tuyến 6-DOF của Quadrotor cấu hình chữ X (X-configuration)
    sử dụng hệ tọa độ quán tính NED (North-East-Down) và hệ tọa độ thân (Body frame).

    Tham số đầu vào (Inputs):
    ------------------------
    1. state : np.ndarray (12,)
        Vector trạng thái của quadrotor:
        - state[0:3]  = [x, y, z]       : Vị trí trong hệ quán tính NED (m) (x: Bắc, y: Đông, z: Xuống)
        - state[3:6]  = [u, v, w]       : Vận tốc tịnh tiến trong hệ thân {B} (m/s)
        - state[6:9]  = [phi, theta, psi]: Các góc Euler Roll, Pitch, Yaw (rad)
        - state[9:12] = [P, Q, R]       : Vận tốc góc trong hệ thân {B} (rad/s)

    2. u_motors : np.ndarray (4,)
        Tín hiệu điều khiển 4 động cơ (tốc độ góc bình phương omega_i^2 hoặc tốc độ góc omega_i tùy quy ước,
        ở đây dùng bình phương tốc độ góc [w1^2, w2^2, w3^2, w4^2] đơn vị (rad/s)^2):
        Quy ước cấu hình chữ X theo chiều kim đồng hồ/ngược chiều chuẩn:
        - Motor 1 (Trước - Phải): quay ngược chiều kim đồng hồ (CCW)
        - Motor 2 (Sau - Phải)  : quay cùng chiều kim đồng hồ (CW)
        - Motor 3 (Sau - Trái)  : quay ngược chiều kim đồng hồ (CCW)
        - Motor 4 (Trước - Trái): quay cùng chiều kim đồng hồ (CW)

    3. params : dict
        Từ điển chứa các tham số vật lý của quadrotor:
        - 'm'   : Khối lượng quadrotor (kg)
        - 'g'   : Gia tốc trọng trường (m/s^2), mặc định 9.81
        - 'Ixx' : Mô-men quán tính quanh trục X_b (kg.m^2)
        - 'Iyy' : Mô-men quán tính quanh trục Y_b (kg.m^2)
        - 'Izz' : Mô-men quán tính quanh trục Z_b (kg.m^2)
        - 'l'   : Chiều dài cánh tay đòn từ tâm đến trục động cơ (m)
        - 'kf'  : Hệ số lực nâng (thrust coefficient) (N / (rad/s)^2)
        - 'km'  : Hệ số mô-men cản (drag/torque coefficient) (N.m / (rad/s)^2)

    Giá trị trả về (Output):
    ------------------------
    d_state : np.ndarray (12,)
        Đạo hàm theo thời gian của vector trạng thái:
        [dx, dy, dz, du, dv, dw, dphi, dtheta, dpsi, dP, dQ, dR]
    """
    # Giải nén vector trạng thái
    x, y, z = state[0:3]
    u, v, w = state[3:6]
    phi, theta, psi = state[6:9]
    P, Q, R = state[9:12]

    # Giải nén tham số vật lý
    m = params['m']
    g = params.get('g', 9.81)
    Ixx = params['Ixx']
    Iyy = params['Iyy']
    Izz = params['Izz']
    l = params['l']
    kf = params['kf']
    km = params['km']

    # Tốc độ bình phương của 4 động cơ
    w1_sq, w2_sq, w3_sq, w4_sq = u_motors

    # 1. Tính tổng lực nâng T và các mô-men điều khiển [L, M, N] cho cấu hình chữ X
    # Khoảng cách hình chiếu lên trục X_b và Y_b với góc 45 độ là l * sin(45) = l / sqrt(2)
    d = l / np.sqrt(2.0)

    T = kf * (w1_sq + w2_sq + w3_sq + w4_sq)                 # Tổng lực đẩy hướng lên (-Z_b)
    L = d * kf * (-w1_sq - w2_sq + w3_sq + w4_sq)             # Rolling moment quanh X_b
    M = d * kf * (w1_sq - w2_sq - w3_sq + w4_sq)              # Pitching moment quanh Y_b
    N = km * (-w1_sq + w2_sq - w3_sq + w4_sq)                # Yawing moment quanh Z_b

    # Các giá trị lượng giác
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    c_theta, s_theta = np.cos(theta), np.sin(theta)
    t_theta = np.tan(theta)
    c_psi, s_psi = np.cos(psi), np.sin(psi)

    # 2. Ma trận xoay Pi(phi, theta, psi) từ hệ thân {B} sang hệ quán tính NED {E} (ZYX Euler)
    R_b2e = np.array([
        [c_theta * c_psi, s_phi * s_theta * c_psi - c_phi * s_psi, c_phi * s_theta * c_psi + s_phi * s_psi],
        [c_theta * s_psi, s_phi * s_theta * s_psi + c_phi * c_psi, c_phi * s_theta * s_psi - s_phi * c_psi],
        [-s_theta,        s_phi * c_theta,                         c_phi * c_theta]
    ])

    # Phương trình động học tịnh tiến: [dx, dy, dz]^T = Pi * [u, v, w]^T
    pos_dot = R_b2e @ np.array([u, v, w])

    # 3. Ngoại lực tác dụng chiếu lên hệ thân {B}: [Fx, Fy, Fz]^T
    # Trọng lực trong hệ NED là [0, 0, m*g]^T -> chiếu sang {B} bằng R_b2e^T * [0, 0, m*g]^T
    # Lực đẩy trong hệ {B} (trục Z_b hướng xuống) là [0, 0, -T]^T
    Fx = -m * g * s_theta
    Fy = m * g * s_phi * c_theta
    Fz = m * g * c_phi * c_theta - T

    # Phương trình động lực học tịnh tiến trong {B} (theo công thức trên bảng):
    # [du, dv, dw]^T = (1/m)*[Fx, Fy, Fz]^T - (omega^B x V^B)
    # Trong đó: omega^B x V^B = [Q*w - R*v, R*u - P*w, P*v - Q*u]^T
    du = (Fx / m) - (Q * w - R * v)
    dv = (Fy / m) - (R * u - P * w)
    dw = (Fz / m) - (P * v - Q * u)

    # 4. Phương trình động học góc Euler (theo trang 2 trong ảnh):
    # [dphi, dtheta, dpsi]^T = T_euler * [P, Q, R]^T
    dphi = P + (t_theta * s_phi) * Q + (t_theta * c_phi) * R
    dtheta = c_phi * Q - s_phi * R
    dpsi = (s_phi / c_theta) * Q + (c_phi / c_theta) * R

    # 5. Phương trình động lực học quay (Euler's rotation equations với ma trận quán tính đối xứng):
    # [L, M, N]^T = I * [dP, dQ, dR]^T + [P, Q, R]^T x (I * [P, Q, R]^T)
    dP = (L - (Izz - Iyy) * Q * R) / Ixx
    dQ = (M - (Ixx - Izz) * P * R) / Iyy
    dR = (N - (Iyy - Ixx) * P * Q) / Izz

    # Ghép thành vector đạo hàm trạng thái (12,)
    d_state = np.array([
        pos_dot[0], pos_dot[1], pos_dot[2],
        du, dv, dw,
        dphi, dtheta, dpsi,
        dP, dQ, dR
    ], dtype=float)

    return d_state


if __name__ == "__main__":
    # Ví dụ chạy thử nghiệm trạng thái lơ lửng (Hover)
    quad_params = {
        'm': 1.0,       # kg
        'g': 9.81,      # m/s^2
        'Ixx': 0.008,   # kg.m^2
        'Iyy': 0.008,   # kg.m^2
        'Izz': 0.015,   # kg.m^2
        'l': 0.225,     # m
        'kf': 1.5e-5,   # N / (rad/s)^2
        'km': 3.0e-7    # N.m / (rad/s)^2
    }

    # Tính tốc độ động cơ cần thiết để lơ lửng: 4 * kf * w_hover^2 = m * g
    w_sq_hover = (quad_params['m'] * quad_params['g']) / (4.0 * quad_params['kf'])
    u_hover = np.array([w_sq_hover, w_sq_hover, w_sq_hover, w_sq_hover])

    # Trạng thái ban đầu đứng yên tại gốc tọa độ
    initial_state = np.zeros(12)

    state_dot = quadrotor_dynamics(initial_state, u_hover, quad_params)
    print("Đạo hàm trạng thái tại điểm cân bằng lơ lửng (Hover):")
    print(np.round(state_dot, 6))