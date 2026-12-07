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
    def __init__(self, mass: float, J: np.ndarray, g: float = 9.81):
        self.m = mass
        self.J = J  # Ma trận quán tính 3x3
        self.g_vec = np.array([0.0, 0.0, g])  # Hệ NED: Z hướng xuống

        # Hệ số điều khiển (có thể tinh chỉnh theo đáp ứng mong muốn)
        self.Kp_pos = np.array([4.0, 4.0, 6.0])
        self.Kd_pos = np.array([3.0, 3.0, 4.0])
        self.Kp_att = np.array([6.0, 6.0, 3.0])
        self.Kp_rate = np.array([0.15, 0.15, 0.08])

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

        # Sai số quaternion (chọn đường quay ngắn nhất qua dấu của q_e[0])
        q_e = quat_error(q, q_cmd)
        sgn = 1.0 if q_e[0] >= 0.0 else -1.0
        omega_cmd = omega_ff + 2.0 * sgn * self.Kp_att * q_e[1:4]

        return coll_cmd, omega_cmd

    def onboard_controller(
        self, omega: np.ndarray, coll_cmd: float, omega_cmd: np.ndarray
    ) -> np.ndarray:
        """Vòng 3: Tính đầu ra điều khiển F_cmd = [Thrust, tau_x, tau_y, tau_z]."""
        e_omega = omega_cmd - omega
        # Khử thành phần phi tuyến Coriolis + phản hồi P vận tốc góc
        tau_cmd = self.Kp_rate * e_omega + np.cross(omega, self.J @ omega)
        return np.array([coll_cmd, tau_cmd[0], tau_cmd[1], tau_cmd[2]])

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
        F_cmd = self.onboard_controller(
            omega=state["omega"],
            coll_cmd=coll_cmd,
            omega_cmd=omega_cmd,
        )
        return F_cmd