import numpy as np
from Dynamic.euler2quat import quat_multiply, rotmat_to_quat, quaternion_to_euler
from Dynamic.quadmodel_quat import quadrotor_dynamics_quaternion


def quat_error(q: np.ndarray, q_cmd: np.ndarray) -> np.ndarray:
    """Tính sai số quaternion q_e = q* (x) q_cmd ở định dạng [w, x, y, z]."""
    q = q / np.linalg.norm(q)
    w1, x1, y1, z1 = q[0], -q[1], -q[2], -q[3]
    w2, x2, y2, z2 = q_cmd
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


class CascadedQuadController:
    def __init__(
        self,
        mass: float,
        J: np.ndarray,
        arm_length: float,
        k_thrust: float,
        k_moment: float,
        w_min: float = 0.0,
        w_max: float = 1200.0,
        g: float = 9.81,
    ):
        self.m = mass
        self.J = J
        self.g_vec = np.array([0.0, 0.0, g])

        # Giới hạn vận tốc góc và tốc độ động cơ [rad/s]
        self.rate_max = np.array([4.0, 4.0, 2.5])
        self.w_min_sq = w_min**2
        self.w_max_sq = w_max**2

        # Hệ số điều khiển
        self.Kp_pos = np.array([4.0, 4.0, 6.0])
        self.Kd_pos = np.array([3.0, 3.0, 4.0])
        self.Kp_att = np.array([6.0, 6.0, 3.0])

        # Gain vòng Rate (đơn vị [1/s] và không thứ nguyên vì sẽ nhân với J)
        self.Kp_rate = np.array([12.0, 12.0, 8.0])
        self.Kd_rate = np.array([0.4, 0.4, 0.2])

        # Xây dựng ma trận Mixer 4x4 cho cấu hình chữ X (hệ NED)
        lx = arm_length * np.cos(np.pi / 4.0)
        ly = arm_length * np.sin(np.pi / 4.0)
        self.M_mix = np.array([
            [k_thrust,       k_thrust,       k_thrust,       k_thrust],
            [-ly * k_thrust, ly * k_thrust,  ly * k_thrust, -ly * k_thrust],
            [lx * k_thrust, -lx * k_thrust,  lx * k_thrust, -lx * k_thrust],
            [k_moment,       k_moment,      -k_moment,      -k_moment],
        ])
        self.M_mix_inv = np.linalg.inv(self.M_mix)
        
    def position_controller(
        self,
        r: np.ndarray,
        v: np.ndarray,
        r_cmd: np.ndarray,
        v_ff: np.ndarray,
        a_ff: np.ndarray,
    ) -> np.ndarray:
        """Vòng 1: Tính gia tốc đặt a_cmd [m/s^2] trong hệ NED."""
        e_r = r_cmd - r
        e_v = v_ff - v
        a_cmd = a_ff + self.Kp_pos * e_r + self.Kd_pos * e_v
        return a_cmd

    def attitude_controller(
        self,
        q: np.ndarray,
        a_cmd: np.ndarray,
        psi_cmd: float,
        omega_ff: np.ndarray = np.zeros(3),
    ) -> tuple[float, np.ndarray]:
        """Vòng 2: Tính tổng lực đẩy coll_cmd [N] và vận tốc góc đặt omega_cmd [rad/s]."""
        # Vector lực cần thiết trong hệ quán tính NED (trừ trọng lực)
        F_des = self.m * (a_cmd - self.g_vec)

        # Tổng lực đẩy (hướng dọc theo trục -Z của thân máy bay)
        coll_cmd = np.linalg.norm(F_des)
        if coll_cmd < 1e-6:
            b3_des = np.array([0.0, 0.0, 1.0])
        else:
            b3_des = -F_des / coll_cmd

        # Dựng hệ trục tọa độ thân mong muốn từ b3_des và góc yaw psi_cmd
        c_psi = np.array([np.cos(psi_cmd), np.sin(psi_cmd), 0.0])
        b2_des = np.cross(b3_des, c_psi)
        b2_des /= np.linalg.norm(b2_des)
        b1_des = np.cross(b2_des, b3_des)

        R_des = np.column_stack((b1_des, b2_des, b3_des))
        q_cmd = rotmat_to_quat(R_des)

        # # Sai số quaternion (chọn đường quay ngắn nhất qua dấu của q_e[0])
        # q_e = quat_error(q, q_cmd)
        # sgn = 1.0 if q_e[0] >= 0.0 else -1.0
        # omega_cmd = omega_ff + 2.0 * sgn * self.Kp_att * q_e[1:4]

        # Chuẩn hóa quaternion trạng thái hiện tại
        q = q / np.linalg.norm(q)
        w, x, y, z = q

        # 1. Trục Z của thân máy bay hiện tại trong hệ quán tính (cột 3 của R(q))
        e_z = np.array([
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ])
        e_z_d = b3_des  # Trục Z mong muốn đã tính từ vector lực F_des

        # 2. Tính quaternion sai số rút gọn qe_red đưa e_z về trùng e_z_d (đường ngắn nhất)
        qe_red = np.zeros(4)
        qe_red[0] = np.dot(e_z, e_z_d) + np.linalg.norm(e_z) * np.linalg.norm(e_z_d)
        qe_red[1:4] = np.cross(e_z, e_z_d)

        norm_qe_red = np.linalg.norm(qe_red)
        if norm_qe_red < 1e-6:
            # Xử lý điểm kỳ dị khi máy bay bị lật úp 180 độ (e_z ngược chiều e_z_d)
            qe_red = np.array([0.0, 1.0, 0.0, 0.0])
        else:
            qe_red /= norm_qe_red

        # Quaternion đặt trung gian (chỉ nghiêng trục chính, chưa xoay yaw)
        qd_red = quat_multiply(qe_red, q)

        # 3. Trích xuất phần lệch Yaw thuần túy và nội suy theo trọng số yaw_w in [0, 1]
        q_mix = quat_error(qd_red, q_cmd)
        sgn_mix = 1.0 if q_mix[0] >= 0.0 else -1.0
        q_mix = q_mix * sgn_mix
        q_mix[0] = np.clip(q_mix[0], -1.0, 1.0)
        q_mix[3] = np.clip(q_mix[3], -1.0, 1.0)

        q_yaw_weighted = np.array([
            np.cos(self.yaw_w * np.arccos(q_mix[0])),
            0.0,
            0.0,
            np.sin(self.yaw_w * np.arcsin(q_mix[3])),
        ])
        q_d = quat_multiply(qd_red, q_yaw_weighted)

        # 4. Tính sai số góc tổng hợp cuối cùng và vận tốc góc đặt
        q_e = quat_error(q, q_d)
        sgn = 1.0 if q_e[0] >= 0.0 else -1.0
        omega_cmd = omega_ff + 2.0 * sgn * self.Kp_att_eff * q_e[1:4]

        return coll_cmd, omega_cmd

    def mixer(self, F_cmd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Phân bổ lực/mô-men F_cmd = [T, tau_x, tau_y, tau_z] sang tốc độ 4 động cơ.
        Trả về:
            w_cmd: tốc độ góc đặt của 4 cánh quạt [rad/s]
            F_actual: lực/mô-men thực tế sau khi kẹp bão hòa động cơ
        """
        w_sq_cmd = self.M_mix_inv @ F_cmd

        # Kẹp trong giới hạn vật lý của động cơ (tránh số âm trước khi lấy căn)
        w_sq_sat = np.clip(w_sq_cmd, self.w_min_sq, self.w_max_sq)

        w_cmd = np.sqrt(w_sq_sat)
        F_actual = self.M_mix @ w_sq_sat
        return w_cmd, F_actual

    def onboard_controller(
        self,
        omega: np.ndarray,
        coll_cmd: float,
        omega_cmd: np.ndarray,
        omega_dot: np.ndarray = np.zeros(3),
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Vòng 3: Điều khiển vận tốc góc (PD + khử Coriolis) kết hợp Mixer.
        Trả về:
            w_cmd: tốc độ 4 rotor [rad/s]
            F_actual: vector [Thrust, tau_x, tau_y, tau_z] thực tế sau bão hòa
        """
        # 1. Giới hạn vận tốc góc đặt như PX4
        omega_cmd_lim = np.clip(omega_cmd, -self.rate_max, self.rate_max)

        # 2. Tính mô-men điều khiển: P trên sai số + D trên gia tốc góc đo + bù Coriolis
        e_omega = omega_cmd_lim - omega
        alpha_cmd = self.Kp_rate * e_omega - self.Kd_rate * omega_dot
        tau_cmd = self.J @ alpha_cmd + np.cross(omega, self.J @ omega)

        F_cmd = np.array([coll_cmd, tau_cmd[0], tau_cmd[1], tau_cmd[2]])

        # 3. Phân bổ sang 4 động cơ qua Mixer
        w_cmd, F_actual = self.mixer(F_cmd)
        return w_cmd, F_actual

    def step(
        self,
        state: dict,
        traj: dict,
    ) -> np.ndarray:
        """Chạy trọn vẹn 1 chu kỳ điều khiển phân tầng."""
        a_cmd = self.position_controller(
            r=state["r"],
            v=state["v"],
            r_cmd=traj["r_cmd"],
            v_ff=traj.get("v_ff", np.zeros(3)),
            a_ff=traj.get("a_ff", np.zeros(3)),
        )
        coll_cmd, omega_cmd = self.attitude_controller(
            q=state["q"],
            a_cmd=a_cmd,
            psi_cmd=traj.get("psi_cmd", 0.0),
            omega_ff=traj.get("omega_ff", np.zeros(3)),
        )
        w_cmd, F_cmd = self.onboard_controller(
            omega=state["omega"],
            coll_cmd=coll_cmd,
            omega_cmd=omega_cmd,
        )
        return w_cmd