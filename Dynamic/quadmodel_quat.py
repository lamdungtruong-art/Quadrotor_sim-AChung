import numpy as np
from euler2quat import (
    normalize_quaternion,
    euler_to_quaternion,
    quaternion_to_euler,
    quat_multiply
)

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


def quaternion_derivative(q: np.ndarray,
                          omega: np.ndarray) -> np.ndarray:
    """
    Quaternion kinematics:

        q_dot = 0.5 * q (x) [0, P, Q, R]

    Quaternion convention: scalar-first.
    Angular velocity is expressed in Body frame.
    """

    q0, q1, q2, q3 = q
    P, Q, R = omega

    q_dot = 0.5 * np.array([
        -q1*P - q2*Q - q3*R,

         q0*P + q2*R - q3*Q,

         q0*Q + q3*P - q1*R,

         q0*R + q1*Q - q2*P
    ])

    return q_dot


def quadrotor_dynamics_quaternion(
    state: np.ndarray,
    u_motors: np.ndarray,
    params: dict
) -> np.ndarray:
    """
    Nonlinear 6-DOF Quadrotor dynamics using quaternion.

    Coordinate systems:
        - Inertial frame: NED
        - Body frame: X forward, Y right, Z down

    State vector (13,):

        state[0:3]   = [x, y, z]       : Position in NED
        state[3:6]   = [u, v, w]       : Velocity in Body
        state[6:10]  = [q0,q1,q2,q3]   : Unit quaternion
        state[10:13] = [P, Q, R]       : Angular velocity in Body

    Motor inputs (4,):

        u_motors = [w1^2, w2^2, w3^2, w4^2]

    Output:
        d_state (13,):
        [dx, dy, dz, du, dv, dw,
         dq0, dq1, dq2, dq3, dP, dQ, dR]
    """

    # ==========================================================
    # 1. Extract states
    # ==========================================================

    x, y, z = state[0:3]
    u, v, w = state[3:6]

    q = state[6:10]

    P, Q, R = state[10:13]

    omega = np.array([P, Q, R])

    # ==========================================================
    # 2. Physical parameters
    # ==========================================================

    m = params['m']
    g = params.get('g', 9.81)

    Ixx = params['Ixx']
    Iyy = params['Iyy']
    Izz = params['Izz']

    l = params['l']
    kf = params['kf']
    km = params['km']

    # ==========================================================
    # 3. Motor thrust and control moments
    # ==========================================================

    w1_sq, w2_sq, w3_sq, w4_sq = u_motors

    d = l / np.sqrt(2.0)

    T = kf * (w1_sq + w2_sq + w3_sq + w4_sq)

    L = d * kf * (
        -w1_sq - w2_sq + w3_sq + w4_sq
    )

    M = d * kf * (
        w1_sq - w2_sq - w3_sq + w4_sq
    )

    N = km * (
        -w1_sq + w2_sq - w3_sq + w4_sq
    )

    # ==========================================================
    # 4. Quaternion rotation matrix
    # ==========================================================

    R_b2e = quaternion_to_rotation_matrix(q)

    # ==========================================================
    # 5. Translational kinematics
    # ==========================================================

    velocity_body = np.array([u, v, w])

    pos_dot = R_b2e @ velocity_body

    # ==========================================================
    # 6. Gravity and thrust in Body frame
    # ==========================================================

    gravity_ned = np.array([0.0, 0.0, m*g])

    gravity_body = R_b2e.T @ gravity_ned

    thrust_body = np.array([0.0, 0.0, -T])

    force_body = gravity_body + thrust_body

    # ==========================================================
    # 7. Translational dynamics
    # ==========================================================

    du = force_body[0]/m - (Q*w - R*v)

    dv = force_body[1]/m - (R*u - P*w)

    dw = force_body[2]/m - (P*v - Q*u)

    # ==========================================================
    # 8. Quaternion kinematics
    # ==========================================================

    q_dot = quaternion_derivative(q, omega)

    # ==========================================================
    # 9. Rotational dynamics
    # ==========================================================

    dP = (
        L - (Izz - Iyy)*Q*R
    ) / Ixx

    dQ = (
        M - (Ixx - Izz)*P*R
    ) / Iyy

    dR = (
        N - (Iyy - Ixx)*P*Q
    ) / Izz

    # ==========================================================
    # 10. Assemble state derivative
    # ==========================================================

    d_state = np.concatenate([
        pos_dot,
        np.array([du, dv, dw]),
        q_dot,
        np.array([dP, dQ, dR])
    ])

    return d_state


# ==============================================================
# Example: Hover equilibrium
# ==============================================================

if __name__ == "__main__":

    quad_params = {
        'm': 1.0,
        'g': 9.81,

        'Ixx': 0.008,
        'Iyy': 0.008,
        'Izz': 0.015,

        'l': 0.225,

        'kf': 1.5e-5,
        'km': 3.0e-7
    }

    # Hover motor speed squared
    w_sq_hover = (
        quad_params['m'] * quad_params['g']
    ) / (4.0 * quad_params['kf'])

    u_hover = np.array([
        w_sq_hover,
        w_sq_hover,
        w_sq_hover,
        w_sq_hover
    ])

    # Initial state:
    # Position = 0
    # Velocity = 0
    # Quaternion = identity [1, 0, 0, 0]
    # Angular velocity = 0

    initial_state = np.zeros(13)

    initial_state[6] = 1.0

    state_dot = quadrotor_dynamics_quaternion(
        initial_state,
        u_hover,
        quad_params
    )

    print("Hover equilibrium - Quaternion model:")
    print(np.round(state_dot, 10))

    print("\nQuaternion norm:")
    print(np.linalg.norm(initial_state[6:10]))
