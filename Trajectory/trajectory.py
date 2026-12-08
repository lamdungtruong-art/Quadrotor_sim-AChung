import numpy as np


class TrajectoryGenerator:
    """
    Bộ tạo quỹ đạo tham chiếu trong hệ quy chiếu NED (North-East-Down).
    Hỗ trợ 5 quỹ đạo từ đơn giản đến phức tạp:
        1. 'hover'      : Bay treo cố định tại một điểm (kiểm tra ổn định tĩnh).
        2. 'min_jerk'   : Di chuyển điểm-tới-điểm mượt bằng đa thức bậc 5 (Minimum-Jerk).
        3. 'circle'     : Quỹ đạo tròn nằm ngang (kiểm tra lực hướng tâm & phối hợp yaw).
        4. 'helix'      : Quỹ đạo xoắn ốc leo cao/hạ độ cao 3D.
        5. 'lemniscate' : Quỹ đạo hình số 8 (Lemniscate of Gerono - đảo chiều Roll/Pitch liên tục).
    """

    def __init__(
        self,
        traj_type: str = "lemniscate",
        g: float = 9.81,
        yaw_mode: str = "tangent",
        fixed_yaw: float = 0.0,
        # Tham số cho 'hover' & 'min_jerk'
        start_pos: np.ndarray = np.array([0.0, 0.0, 0.0]),
        end_pos: np.ndarray = np.array([3.0, -2.0, -4.0]),
        duration: float = 6.0,
        # Tham số cho 'circle', 'helix', 'lemniscate'
        center: np.ndarray = np.array([0.0, 0.0, -3.0]),
        radius_x: float = 3.0,
        radius_y: float = 3.0,
        omega_traj: float = 0.8,
        climb_rate: float = -0.3,  # Âm là bay lên trong hệ NED [m/s]
    ):
        self.traj_type = traj_type.lower()
        self.g_vec = np.array([0.0, 0.0, g])
        self.yaw_mode = yaw_mode  # 'tangent' (mũi hướng theo vận tốc) hoặc 'fixed'
        self.fixed_yaw = fixed_yaw

        self.start_pos = np.asarray(start_pos, dtype=float)
        self.end_pos = np.asarray(end_pos, dtype=float)
        self.duration = max(float(duration), 1e-3)

        self.center = np.asarray(center, dtype=float)
        self.rx = float(radius_x)
        self.ry = float(radius_y)
        self.w = float(omega_traj)
        self.climb_rate = float(climb_rate)

    def get_reference(self, t: float) -> dict:
        """Tính toàn bộ trạng thái quỹ đạo tham chiếu tại thời điểm t [s]."""
        if self.traj_type == "hover":
            r, v, a, j = self._traj_hover(t)
        elif self.traj_type == "min_jerk":
            r, v, a, j = self._traj_min_jerk(t)
        elif self.traj_type == "circle":
            r, v, a, j = self._traj_circle(t)
        elif self.traj_type == "helix":
            r, v, a, j = self._traj_helix(t)
        elif self.traj_type == "lemniscate":
            r, v, a, j = self._traj_lemniscate(t)
        else:
            raise ValueError(f"Không hỗ trợ loại quỹ đạo: '{self.traj_type}'")

        psi_cmd, psi_dot_ff = self._compute_yaw_reference(v, a)
        omega_ff = self._compute_flatness_omega_ff(a, j, psi_cmd, psi_dot_ff)

        return {
            "r_cmd": r,
            "v_ff": v,
            "a_ff": a,
            "j_ff": j,
            "psi_cmd": psi_cmd,
            "psi_dot_ff": psi_dot_ff,
            "omega_ff": omega_ff,
        }

    # =========================================================================
    # 1. CÁC QUỸ ĐẠO TỪ ĐƠN GIẢN ĐẾN PHỨC TẠP
    # =========================================================================

    def _traj_hover(self, t: float):
        """Mức 1: Bay treo cố định tại end_pos."""
        r = self.end_pos.copy()
        v = np.zeros(3)
        a = np.zeros(3)
        j = np.zeros(3)
        return r, v, a, j

    def _traj_min_jerk(self, t: float):
        """Mức 2: Quỹ đạo điểm-tới-điểm đa thức bậc 5 (v, a đầu và cuối bằng 0)."""
        if t <= 0.0:
            return self.start_pos.copy(), np.zeros(3), np.zeros(3), np.zeros(3)
        if t >= self.duration:
            return self.end_pos.copy(), np.zeros(3), np.zeros(3), np.zeros(3)

        tau = t / self.duration
        T = self.duration
        delta = self.end_pos - self.start_pos

        # Đa thức s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5 và các đạo hàm
        s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
        ds = (30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4) / T
        dds = (60.0 * tau - 180.0 * tau**2 + 120.0 * tau**3) / (T**2)
        ddds = (60.0 - 360.0 * tau + 360.0 * tau**2) / (T**3)

        r = self.start_pos + delta * s
        v = delta * ds
        a = delta * dds
        j = delta * ddds
        return r, v, a, j

    def _traj_circle(self, t: float):
        """Mức 3: Quỹ đạo tròn nằm ngang bán kính rx tại độ cao center[2]."""
        wt = self.w * t
        c, s = np.cos(wt), np.sin(wt)

        r = self.center + np.array([self.rx * c, self.rx * s, 0.0])
        v = np.array([-self.rx * self.w * s, self.rx * self.w * c, 0.0])
        a = np.array([-self.rx * (self.w**2) * c, -self.rx * (self.w**2) * s, 0.0])
        j = np.array([self.rx * (self.w**3) * s, -self.rx * (self.w**3) * c, 0.0])
        return r, v, a, j

    def _traj_helix(self, t: float):
        """Mức 4: Quỹ đạo xoắn ốc 3D (xoay tròn kết hợp thay đổi độ cao đều)."""
        r, v, a, j = self._traj_circle(t)
        r[2] = self.center[2] + self.climb_rate * t
        v[2] = self.climb_rate
        return r, v, a, j

    def _traj_lemniscate(self, t: float):
        """
        Mức 5: Quỹ đạo hình số 8 (Lemniscate of Gerono).
        x(t) = cx + rx * sin(wt), y(t) = cy + ry * sin(wt) * cos(wt) = cy + 0.5 * ry * sin(2wt)
        """
        wt = self.w * t
        w2 = self.w**2
        w3 = self.w**3

        s1, c1 = np.sin(wt), np.cos(wt)
        s2, c2 = np.sin(2.0 * wt), np.cos(2.0 * wt)

        r = self.center + np.array([
            self.rx * s1,
            0.5 * self.ry * s2,
            0.0,
        ])
        v = np.array([
            self.rx * self.w * c1,
            self.ry * self.w * c2,
            0.0,
        ])
        a = np.array([
            -self.rx * w2 * s1,
            -2.0 * self.ry * w2 * s2,
            0.0,
        ])
        j = np.array([
            -self.rx * w3 * c1,
            -4.0 * self.ry * w3 * c2,
            0.0,
        ])
        return r, v, a, j

    # =========================================================================
    # 2. TÍNH YAW & VẬN TỐC GÓC FEEDFORWARD (DIFFERENTIAL FLATNESS)
    # =========================================================================

    def _compute_yaw_reference(self, v: np.ndarray, a: np.ndarray):
        """Tính góc hướng mũi psi_cmd và tốc độ xoay mũi psi_dot_ff."""
        if self.yaw_mode == "fixed":
            return self.fixed_yaw, 0.0

        # Chế độ 'tangent': hướng mũi tiếp tuyến với quỹ đạo trên mặt phẳng ngang NE
        speed_xy_sq = v[0] ** 2 + v[1] ** 2
        if speed_xy_sq < 1e-4:
            return self.fixed_yaw, 0.0

        psi_cmd = np.arctan2(v[1], v[0])
        # Đạo hàm của atan2(vy, vx) = (vx * ay - vy * ax) / (vx^2 + vy^2)
        psi_dot_ff = (v[0] * a[1] - v[1] * a[0]) / speed_xy_sq
        return psi_cmd, psi_dot_ff

    def _compute_flatness_omega_ff(
        self, a_ff: np.ndarray, j_ff: np.ndarray, psi: float, psi_dot: float
    ) -> np.ndarray:
        """
        Dùng tính phẳng vi phân (Differential Flatness) trong hệ NED để tính chính xác
        vector vận tốc góc đặt omega_ff = [p_ff, q_ff, r_ff] trong hệ Body mong muốn.
        """
        # Vector lực đẩy riêng phần: f_spec = a_ff - g_vec
        f_spec = a_ff - self.g_vec
        thrust_norm = np.linalg.norm(f_spec)
        if thrust_norm < 1e-6:
            return np.zeros(3)

        # Dựng hệ trục Body mong muốn [b1, b2, b3]
        b3 = -f_spec / thrust_norm
        c_psi = np.array([np.cos(psi), np.sin(psi), 0.0])
        c_psi_dot = psi_dot * np.array([-np.sin(psi), np.cos(psi), 0.0])

        b2 = np.cross(b3, c_psi)
        norm_b2 = np.linalg.norm(b2)
        if norm_b2 < 1e-6:
            return np.zeros(3)
        b2 /= norm_b2
        b1 = np.cross(b2, b3)

        # Đạo hàm của trục b3 theo thời gian: b3_dot = -(j_ff - (j_ff . b3) * b3) / ||f_spec||
        j_perp = j_ff - np.dot(j_ff, b3) * b3
        b3_dot = -j_perp / thrust_norm

        # Chiếu lên b1, b2 để lấy p_ff và q_ff
        p_ff = -np.dot(b3_dot, b2)
        q_ff = np.dot(b3_dot, b1)

        # Giải r_ff từ điều kiện trực giao b2 . c_psi = 0
        denom = np.dot(b1, c_psi)
        if abs(denom) < 1e-6:
            r_ff = 0.0
        else:
            r_ff = (p_ff * np.dot(b3, c_psi) - np.dot(b2, c_psi_dot)) / denom

        return np.array([p_ff, q_ff, r_ff])