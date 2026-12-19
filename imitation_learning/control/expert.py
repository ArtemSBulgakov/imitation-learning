"""Privileged expert for target following.

The expert sees the full simulator state (true car position, velocity and a
low-pass filtered car heading) and outputs the same high-level command as the
learned policy: [vx, vy, vz, yaw_rate] in the drone heading frame, normalised.

    p_des    = p_car - d* h_car + h* e_z                      (stay d* behind the car, h* above ground)
    v_cmd_xy = v_car_xy + K_p (p_des - p)_xy                  (velocity feed-forward + P correction)
    v_cmd_z  = K_z (h* - z)
    yaw_rate = K_psi wrap(bearing - yaw) + d(bearing)/dt      (keep the car centred in the image)

It is a pure function of the state, so it can label *any* state visited by the
learner, which is exactly what DAgger needs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from imitation_learning.control.lowlevel import wrap


@dataclass
class ExpertGains:
    kp_xy: float = 1.2
    kp_z: float = 1.5
    k_yaw: float = 3.0
    v_ff: float = 1.0  # car-velocity feed-forward weight


class Expert:
    def __init__(self, env_cfg, gains: ExpertGains | None = None):
        self.cfg = env_cfg
        self.g = gains or ExpertGains()

    def __call__(self, s: dict) -> np.ndarray:
        cfg, g = self.cfg, self.g
        p, v, yaw = s["p"], s["v"], s["yaw"]
        pc, vc, h = s["car_p"], s["car_v"], s["car_heading"]
        p_des = np.array([*(pc[:2] - cfg.follow_dist * h), cfg.follow_height])
        e = p_des - p
        v_xy = g.v_ff * vc[:2] + g.kp_xy * e[:2]
        n = np.linalg.norm(v_xy)
        if n > cfg.v_xy_max:
            v_xy *= cfg.v_xy_max / n
        vz = np.clip(g.kp_z * e[2], -cfg.v_z_max, cfg.v_z_max)
        rel = pc[:2] - p[:2]
        rel_v = vc[:2] - v[:2]
        bearing = np.arctan2(rel[1], rel[0])
        bearing_rate = (rel[0] * rel_v[1] - rel[1] * rel_v[0]) / max(rel @ rel, 0.25)
        r = np.clip(g.k_yaw * wrap(bearing - yaw) + bearing_rate, -cfg.yaw_rate_max, cfg.yaw_rate_max)
        c, s_ = np.cos(yaw), np.sin(yaw)
        a = np.array([c * v_xy[0] + s_ * v_xy[1], -s_ * v_xy[0] + c * v_xy[1], vz, r])
        return (a / cfg.action_scale).astype(np.float32)
