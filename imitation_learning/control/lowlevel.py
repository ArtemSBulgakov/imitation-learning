"""Low-level flight controller for the Skydio X2.

Cascaded design shared by the expert and every learned policy:

    high-level command (v_cmd in world frame, yaw-rate)  [20 Hz, from expert/policy]
        -> velocity loop  (PI on velocity, tilt-limited)    -> desired acceleration a_des
        -> geometric attitude controller on SO(3) (Lee et al., 2010)
        -> control allocation (4 rotor thrusts from collective thrust + body torques)  [200 Hz]

The learned policy therefore only decides *where to fly*, while stabilization stays
model-based. This keeps the imitation-learning problem about following behaviour,
not about rotor-level stabilization (see PROJECT.md for the motivation).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

G = 9.81


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=np.float64))
    return R.reshape(3, 3)


def vee(M: np.ndarray) -> np.ndarray:
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def yaw_of(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


@dataclass
class LowLevelGains:
    kv_xy: float = 3.0  # velocity P gain  [1/s]
    kv_z: float = 4.0
    ki_xy: float = 0.6  # velocity I gain  [1/s^2]
    ki_z: float = 1.0
    i_lim: float = 2.0  # anti-windup limit of the velocity integrator [m]
    max_tilt_deg: float = 35.0
    az_min: float = -5.0
    az_max: float = 6.0
    k_att: tuple = (140.0, 140.0, 8.0)  # attitude stiffness [1/s^2] (scaled by inertia)
    k_rate: tuple = (22.0, 22.0, 4.0)  # body-rate damping  [1/s]  (yaw authority of the X2 is small)
    cmd_tau: float = 0.06  # first-order smoothing of the 20 Hz velocity command [s]
    yaw_ref_slack: float = 0.6  # max |yaw_ref - yaw| (anti wind-up) [rad]


class VelocityController:
    def __init__(self, model: mujoco.MjModel, gains: LowLevelGains | None = None):
        self.g = gains or LowLevelGains()
        bid = model.body("x2").id
        self.body_id = bid
        self.mass = float(model.body_subtreemass[bid])
        Ri = quat_to_mat(model.body_iquat[bid])
        self.J = Ri @ np.diag(model.body_inertia[bid]) @ Ri.T
        com = model.body_ipos[bid]
        # Allocation matrix: thrusts u_i -> [Fz, tau_x, tau_y, tau_z] in the body frame.
        B = np.zeros((4, 4))
        for i in range(4):
            act = model.actuator(f"thrust{i + 1}")
            sid = act.trnid[0]
            r = model.site_pos[sid] - com
            gear = model.actuator_gear[act.id]
            B[0, i] = gear[2]
            B[1, i] = r[1] * gear[2]
            B[2, i] = -r[0] * gear[2]
            B[3, i] = gear[5]
        self.Binv = np.linalg.inv(B)
        self.u_max = float(model.actuator_ctrlrange[model.actuator("thrust1").id][1])
        self.qadr = model.joint("x2_free").qposadr[0]
        self.vadr = model.joint("x2_free").dofadr[0]
        self.reset(0.0)

    def reset(self, yaw: float):
        self.yaw_ref = yaw
        self.int_v = np.zeros(3)
        self.v_cmd_f = None

    def compute(self, data: mujoco.MjData, v_cmd: np.ndarray, yaw_rate_cmd: float, dt: float) -> np.ndarray:
        g = self.g
        q = data.qpos[self.qadr + 3 : self.qadr + 7]
        R = quat_to_mat(q)
        v = data.qvel[self.vadr : self.vadr + 3]  # world frame
        w = data.qvel[self.vadr + 3 : self.vadr + 6]  # body frame

        # smooth the piecewise-constant high-level command
        if self.v_cmd_f is None:
            self.v_cmd_f = np.array(v_cmd, dtype=float)
        alpha = dt / (g.cmd_tau + dt)
        self.v_cmd_f += alpha * (np.asarray(v_cmd) - self.v_cmd_f)

        # ---- velocity loop -> desired acceleration
        ev = self.v_cmd_f - v
        self.int_v += ev * dt
        self.int_v = np.clip(self.int_v, -g.i_lim, g.i_lim)
        a = np.empty(3)
        a[:2] = g.kv_xy * ev[:2] + g.ki_xy * self.int_v[:2]
        a[2] = g.kv_z * ev[2] + g.ki_z * self.int_v[2]
        a[2] = np.clip(a[2], g.az_min, g.az_max)
        a_xy_max = (G + a[2]) * np.tan(np.deg2rad(g.max_tilt_deg))
        n = np.linalg.norm(a[:2])
        if n > a_xy_max:
            a[:2] *= a_xy_max / n
        f_des = self.mass * (a + np.array([0.0, 0.0, G]))

        # ---- yaw reference integration (with anti wind-up)
        yaw = yaw_of(R)
        self.yaw_ref = wrap(self.yaw_ref + yaw_rate_cmd * dt)
        dy = wrap(self.yaw_ref - yaw)
        if abs(dy) > g.yaw_ref_slack:
            self.yaw_ref = wrap(yaw + np.sign(dy) * g.yaw_ref_slack)

        # ---- desired attitude
        b3 = f_des / np.linalg.norm(f_des)
        b1c = np.array([np.cos(self.yaw_ref), np.sin(self.yaw_ref), 0.0])
        b2 = np.cross(b3, b1c)
        b2 /= np.linalg.norm(b2)
        b1 = np.cross(b2, b3)
        Rd = np.column_stack([b1, b2, b3])
        thrust = float(f_des @ R[:, 2])

        eR = 0.5 * vee(Rd.T @ R - R.T @ Rd)
        w_des = R.T @ np.array([0.0, 0.0, yaw_rate_cmd])
        ew = w - w_des
        k_att = np.asarray(g.k_att)
        k_rate = np.asarray(g.k_rate)
        tau = self.J @ (-k_att * eR - k_rate * ew) + np.cross(w, self.J @ w)

        return self.allocate(thrust, tau)

    def allocate(self, thrust: float, tau: np.ndarray) -> np.ndarray:
        """Mixer with yaw de-prioritisation: rotor drag-torque gives the X2 little yaw authority,
        so if the yaw torque would saturate a rotor it is scaled down first (as in PX4), keeping
        collective thrust and roll/pitch torques intact."""
        u_base = self.Binv[:, :3] @ np.array([thrust, tau[0], tau[1]])
        u_yaw = self.Binv[:, 3] * tau[2]
        scale = 1.0
        for ub, uy in zip(u_base, u_yaw):
            if uy > 1e-9:
                scale = min(scale, max(0.0, (self.u_max - ub) / uy))
            elif uy < -1e-9:
                scale = min(scale, max(0.0, (0.0 - ub) / uy))
        return np.clip(u_base + scale * u_yaw, 0.0, self.u_max)
