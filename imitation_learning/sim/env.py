"""Quadrotor target-following environment (MuJoCo).

* physics: 200 Hz (Skydio X2 + MuSHR car), low-level flight controller at 200 Hz
* high-level decision rate: 20 Hz  (expert or learned policy)
* action (normalised to [-1, 1]):  [vx, vy, vz, yaw_rate]  in the drone *heading* frame
  (x forward along the drone yaw, y left, z up) -> invariant to the world yaw.
* observation for the learner (no privileged information):
    - colour-blob detection of the car in the onboard camera image (6)
    - proprioception: velocity in the heading frame (3), body rates (3),
      gravity direction in body frame (2, roll/pitch), altitude (1)
* privileged state (expert only): true car pose, velocity and heading.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from imitation_learning.control.lowlevel import VelocityController, quat_to_mat, yaw_of
from imitation_learning.perception.detector import DET_DIM, ColorBlobDetector
from imitation_learning.sim.scenarios import CarProgram, Scenario
from imitation_learning.sim.scene import SceneConfig, build_model

PROPRIO_DIM = 9
FRAME_DIM = DET_DIM + PROPRIO_DIM  # 15
ACT_DIM = 4
WHEEL_R = 0.048  # effective MuSHR wheel radius (calibrated, see scripts/check_sim.py)
CAR_WIDTH = 0.27  # MuSHR width incl. wheels [m]; only used by the geometric (no-render) detector


@dataclass
class EnvConfig:
    scene: SceneConfig = field(default_factory=SceneConfig)
    control_hz: float = 20.0
    follow_dist: float = 2.0  # desired horizontal distance behind the car [m]
    follow_height: float = 1.6  # desired altitude [m]
    heading_tau: float = 1.0  # time constant of the car-heading filter used by the expert [s]
    v_xy_max: float = 6.0
    v_z_max: float = 1.5
    yaw_rate_max: float = 2.0
    lost_timeout: float = 2.0  # episode fails if the target is not detected for this long [s]
    max_dist: float = 10.0  # ... or if the drone is farther than this from the car [m]
    init_pos_noise: float = 0.4
    init_yaw_noise: float = 0.25
    render: bool = True
    wind_std: float = 0.0  # std of horizontal wind-gust force on the drone [N] (Ornstein-Uhlenbeck)
    wind_tau: float = 2.0  # gust correlation time [s]

    @property
    def action_scale(self) -> np.ndarray:
        return np.array([self.v_xy_max, self.v_xy_max, self.v_z_max, self.yaw_rate_max])


class FollowEnv:
    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self.model = build_model(self.cfg.scene)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.dt = m.opt.timestep
        self.n_sub = int(round(1.0 / (self.cfg.control_hz * self.dt)))
        self.ctrl = VelocityController(m)
        self.dq = m.joint("x2_free").qposadr[0]
        self.dv = m.joint("x2_free").dofadr[0]
        self.cq = m.joint("car_free").qposadr[0]
        self.cv = m.joint("car_free").dofadr[0]
        self.car_site = m.site("car_center").id
        self.a_steer = m.actuator("car_steer").id
        self.a_throttle = m.actuator("car_throttle").id
        self.gyro_adr = m.sensor_adr[m.sensor("body_gyro").id]
        self.detector = ColorBlobDetector()
        self.renderer = None
        if self.cfg.render:
            sc = self.cfg.scene
            self.renderer = mujoco.Renderer(m, sc.cam_height, sc.cam_width)
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.cam_id = m.camera("drone_cam").id
        self.drone_body = m.body("x2").id
        self.wind_std = self.cfg.wind_std
        self.cam_offset = m.cam_pos[self.cam_id].copy()
        th = np.deg2rad(self.cfg.scene.cam_pitch_deg)
        # camera axes in the (level) heading frame: x_img=-y, y_img=(sin th,0,cos th), z=-(view dir)
        self.cam_R_level = np.array([[0.0, np.sin(th), -np.cos(th)], [-1.0, 0.0, 0.0], [0.0, np.cos(th), np.sin(th)]])

    # ------------------------------------------------------------------ state
    def drone_state(self):
        d = self.data
        p = d.qpos[self.dq : self.dq + 3].copy()
        R = quat_to_mat(d.qpos[self.dq + 3 : self.dq + 7])
        v = d.qvel[self.dv : self.dv + 3].copy()
        w = d.qvel[self.dv + 3 : self.dv + 6].copy()
        return p, R, v, w

    def car_state(self):
        d = self.data
        p = d.site_xpos[self.car_site].copy()
        Rc = quat_to_mat(d.qpos[self.cq + 3 : self.cq + 7])
        v = d.qvel[self.cv : self.cv + 3].copy()
        return p, Rc, v

    def privileged(self) -> dict:
        p, R, v, w = self.drone_state()
        pc, Rc, vc = self.car_state()
        return dict(
            t=self.t,
            p=p,
            R=R,
            v=v,
            w=w,
            yaw=yaw_of(R),
            car_p=pc,
            car_v=vc,
            car_yaw=yaw_of(Rc),
            car_heading=self.heading.copy(),
        )

    # ------------------------------------------------------------------ reset
    def reset(self, scenario: Scenario, seed: int | None = None):
        cfg = self.cfg
        rng = np.random.default_rng(scenario.seed * 7919 + 13 if seed is None else seed)
        self.scenario = scenario
        self.program = CarProgram(scenario)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        car_yaw = rng.uniform(-np.pi, np.pi)
        d.qpos[self.cq : self.cq + 3] = [0.0, 0.0, 0.0]
        d.qpos[self.cq + 3 : self.cq + 7] = [np.cos(car_yaw / 2), 0, 0, np.sin(car_yaw / 2)]
        hvec = np.array([np.cos(car_yaw), np.sin(car_yaw)])
        start = -cfg.follow_dist * hvec + rng.normal(0, cfg.init_pos_noise, 2)
        z0 = cfg.follow_height + rng.normal(0, 0.15)
        bearing = np.arctan2(-start[1], -start[0]) + rng.normal(0, cfg.init_yaw_noise)
        d.qpos[self.dq : self.dq + 3] = [start[0], start[1], z0]
        d.qpos[self.dq + 3 : self.dq + 7] = [np.cos(bearing / 2), 0, 0, np.sin(bearing / 2)]
        mujoco.mj_forward(m, d)
        hover = self.ctrl.mass * 9.81 / 4
        d.ctrl[:4] = hover
        self.ctrl.reset(bearing)
        self.heading = hvec.copy()
        self.t = 0.0
        self.lost_time = 0.0
        self.done = False
        self.fail_reason = ""
        self.last_image = None
        self.wind_rng = np.random.default_rng(scenario.seed * 31 + 7)
        self.wind = np.zeros(3)
        d.xfrc_applied[:] = 0.0
        return self._observe()

    # ------------------------------------------------------------------ step
    def action_to_world(self, a_norm: np.ndarray, yaw: float):
        a = np.clip(np.asarray(a_norm, dtype=float), -1.0, 1.0) * self.cfg.action_scale
        c, s = np.cos(yaw), np.sin(yaw)
        v_world = np.array([c * a[0] - s * a[1], s * a[0] + c * a[1], a[2]])
        return v_world, float(a[3])

    def step(self, a_norm: np.ndarray):
        m, d = self.model, self.data
        _, R, _, _ = self.drone_state()
        v_cmd, r_cmd = self.action_to_world(a_norm, yaw_of(R))
        if self.wind_std > 0:
            rho = np.exp(-self.n_sub * self.dt / self.cfg.wind_tau)
            self.wind[:2] = rho * self.wind[:2] + np.sqrt(1 - rho**2) * self.wind_rng.normal(0, self.wind_std, 2)
            d.xfrc_applied[self.drone_body, :3] = self.wind
        for _ in range(self.n_sub):
            v_des, steer = self.program(self.t)
            d.ctrl[self.a_steer] = steer
            d.ctrl[self.a_throttle] = v_des / WHEEL_R
            d.ctrl[:4] = self.ctrl.compute(d, v_cmd, r_cmd, self.dt)
            mujoco.mj_step(m, d)
            self.t += self.dt
        # car-heading filter (used only by the privileged expert)
        _, _, vc = self.car_state()
        sp = np.linalg.norm(vc[:2])
        if sp > 0.3:
            h_dt = self.n_sub * self.dt
            self.heading += (h_dt / self.cfg.heading_tau) * (vc[:2] / sp - self.heading)
            self.heading /= np.linalg.norm(self.heading)
        obs = self._observe()
        info = self._metrics(obs)
        return obs, info

    # ------------------------------------------------------------------ observation
    def update_gimbal(self):
        """Overwrite the camera pose with a roll/pitch-stabilised one (yaw follows the drone)."""
        if not self.cfg.scene.gimbal:
            return
        p, R, _, _ = self.drone_state()
        yaw = yaw_of(R)
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self.data.cam_xpos[self.cam_id] = p + R @ self.cam_offset
        self.data.cam_xmat[self.cam_id] = (Rz @ self.cam_R_level).ravel()

    def render_onboard(self) -> np.ndarray:
        self.update_gimbal()
        self.renderer.update_scene(self.data, camera=self.cam_id)
        return self.renderer.render()

    def proprio(self) -> np.ndarray:
        p, R, v, _ = self.drone_state()
        yaw = yaw_of(R)
        c, s = np.cos(yaw), np.sin(yaw)
        v_h = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])
        gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3]
        g_body = R.T @ np.array([0.0, 0.0, -1.0])
        return np.concatenate([v_h, gyro, g_body[:2], [p[2]]]).astype(np.float32)

    def _observe(self) -> dict:
        if self.renderer is not None:
            img = self.render_onboard()
            det = self.detector(img)
            self.last_image = img
        else:
            img, det = None, self.geometric_detection()
        return dict(det=det, proprio=self.proprio(), image=img)

    def geometric_detection(self) -> np.ndarray:
        """Pin-hole projection of the car centre (used for testing / when rendering is off)."""
        d = self.data
        sc = self.cfg.scene
        self.update_gimbal()
        cam_p = d.cam_xpos[self.cam_id]
        cam_R = d.cam_xmat[self.cam_id].reshape(3, 3)
        rel = cam_R.T @ (d.site_xpos[self.car_site] - cam_p)
        if rel[2] >= -0.1:
            return np.zeros(DET_DIM, dtype=np.float32)
        f = 0.5 * sc.cam_height / np.tan(np.deg2rad(sc.cam_fovy_deg) / 2)
        x = f * rel[0] / -rel[2]
        y = -f * rel[1] / -rel[2]
        u, v = x / (sc.cam_width / 2), y / (sc.cam_height / 2)
        if abs(u) > 1 or abs(v) > 1:
            return np.zeros(DET_DIM, dtype=np.float32)
        size = CAR_WIDTH * f / -rel[2] / sc.cam_width
        return np.array([u, v, size, size, size * sc.cam_width / sc.cam_height, 1.0], dtype=np.float32)

    # ------------------------------------------------------------------ metrics / termination
    def desired_point(self):
        pc, _, _ = self.car_state()
        return np.array([*(pc[:2] - self.cfg.follow_dist * self.heading), self.cfg.follow_height])

    def _metrics(self, obs) -> dict:
        p, R, v, w = self.drone_state()
        pc, _, vc = self.car_state()
        det = obs["det"]
        seen = det[5] > 0.5
        h_dt = self.n_sub * self.dt
        self.lost_time = 0.0 if seen else self.lost_time + h_dt
        dist_h = float(np.linalg.norm(pc[:2] - p[:2]))
        tilt = float(np.arccos(np.clip(R[2, 2], -1, 1)))
        if p[2] < 0.25:
            self.done, self.fail_reason = True, "crash"
        elif tilt > np.deg2rad(75):
            self.done, self.fail_reason = True, "flip"
        elif self.lost_time > self.cfg.lost_timeout:
            self.done, self.fail_reason = True, "lost"
        elif dist_h > self.cfg.max_dist:
            self.done, self.fail_reason = True, "far"
        elif self.t >= self.scenario.duration - 1e-6:
            self.done = True
        return dict(
            t=self.t,
            seen=float(seen),
            dist_h=dist_h,
            alt=float(p[2]),
            center_err=float(np.hypot(det[0], det[1])) if seen else np.nan,
            pos_err=float(np.linalg.norm(self.desired_point() - p)),
            car_speed=float(np.linalg.norm(vc[:2])),
            drone_speed=float(np.linalg.norm(v[:2])),
            tilt=tilt,
        )
