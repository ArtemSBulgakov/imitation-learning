"""Sanity checks of the simulation stack (run first).

    uv run python -m imitation_learning.scripts.check_sim

1. model summary and simulation / rendering speed
2. hover stability of the low-level controller
3. step response of the velocity + yaw-rate controller
4. MuSHR car: speed calibration and turning radius vs. kinematic bicycle model
5. detector accuracy vs. pin-hole projection of the true car position
6. mosaic of onboard camera frames with detections
"""

from __future__ import annotations

import json
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from imitation_learning.control.expert import Expert
from imitation_learning.control.lowlevel import yaw_of
from imitation_learning.paths import CHECKS
from imitation_learning.sim.env import WHEEL_R, EnvConfig, FollowEnv
from imitation_learning.sim.scenarios import ALL_FAMILIES, WHEELBASE, Scenario
from imitation_learning.viz.style import apply_style

apply_style()


def freeze_car(env):
    env.program.v[:] = 0.0
    env.program.s[:] = 0.0


def main():
    out = {}
    env = FollowEnv(EnvConfig())
    m = env.model
    out["model"] = dict(
        timestep=m.opt.timestep,
        control_hz=env.cfg.control_hz,
        drone_mass=env.ctrl.mass,
        drone_inertia_diag=np.diag(env.ctrl.J).round(5).tolist(),
        car_mass=float(m.body_subtreemass[m.body("car").id]),
        nbody=m.nbody,
        nu=m.nu,
        max_thrust_per_rotor=env.ctrl.u_max,
        thrust_to_weight=4 * env.ctrl.u_max / (env.ctrl.mass * 9.81),
    )

    # ---------------------------------------------------------------- speed
    env.reset(Scenario("cruise", 0))
    t0 = time.time()
    n = 200
    for _ in range(n):
        env.step(np.zeros(4))
    out["speed"] = dict(control_step_ms=(time.time() - t0) / n * 1e3)
    t0 = time.time()
    for _ in range(200):
        env.render_onboard()
    out["speed"]["render_ms"] = (time.time() - t0) / 200 * 1e3
    d = mujoco.MjData(m)
    t0 = time.time()
    for _ in range(5000):
        mujoco.mj_step(m, d)
    out["speed"]["physics_step_us"] = (time.time() - t0) / 5000 * 1e6

    # ---------------------------------------------------------------- hover
    env.reset(Scenario("cruise", 0))
    freeze_car(env)
    p0, R0, _, _ = env.drone_state()
    for _ in range(int(10 * env.cfg.control_hz)):
        env.step(np.zeros(4))
    p1, R1, v1, _ = env.drone_state()
    out["hover_10s"] = dict(
        drift_xy_m=float(np.linalg.norm(p1[:2] - p0[:2])),
        drift_z_m=float(p1[2] - p0[2]),
        yaw_drift_deg=float(np.degrees(yaw_of(R1) - yaw_of(R0))),
        final_speed=float(np.linalg.norm(v1)),
    )

    # ---------------------------------------------------------------- step response
    env.reset(Scenario("cruise", 0))
    freeze_car(env)
    sc = env.cfg.action_scale
    seq = [(1.0, [0, 0, 0, 0]), (3.0, [3.0, 0, 0, 0]), (3.0, [0, -2.0, 0, 0]), (2.0, [0, 0, 1.0, 0]), (3.0, [0, 0, 0, 1.5]), (2.0, [0, 0, -1.0, 0]), (2.0, [0, 0, 0, 0])]
    log = []
    for dur, cmd in seq:
        for _ in range(int(dur * env.cfg.control_hz)):
            _, R, v, w = env.drone_state()
            yaw = yaw_of(R)
            c, s = np.cos(yaw), np.sin(yaw)
            vh = [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]]
            log.append([env.t, *cmd, *vh, (R @ w)[2], np.degrees(np.arccos(R[2, 2]))])
            env.step(np.array(cmd) / sc)
    L = np.array(log)
    fig, ax = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    names = ["$v_x$ (forward) [m/s]", "$v_y$ (left) [m/s]", "$v_z$ (up) [m/s]", "yaw rate [rad/s]"]
    for i in range(4):
        a = ax.flat[i]
        a.plot(L[:, 0], L[:, 1 + i], "--", label="command", color="#888")
        a.plot(L[:, 0], L[:, 5 + i], label="measured", color="#1f77b4")
        a.set_ylabel(names[i])
        a.legend(loc="upper right", fontsize=8)
    ax[1, 0].set_xlabel("time [s]")
    ax[1, 1].set_xlabel("time [s]")
    fig.suptitle("Low-level velocity/yaw-rate controller: step response (Skydio X2)")
    fig.tight_layout()
    fig.savefig(CHECKS / "lowlevel_step_response.png", dpi=150)
    plt.close(fig)
    # rise-time (10-90%) of the vx step
    seg = L[(L[:, 0] >= 1.0) & (L[:, 0] < 4.0)]
    t10 = seg[np.argmax(seg[:, 5] > 0.3), 0] - 1.0
    t90 = seg[np.argmax(seg[:, 5] > 2.7), 0] - 1.0
    out["step_response"] = dict(vx_rise_time_10_90_s=float(t90 - t10), max_tilt_deg=float(L[:, 9].max()), vx_final=float(seg[-1, 5]))

    # ---------------------------------------------------------------- car calibration
    car = []
    for v_des in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
        env.reset(Scenario("cruise", 0))
        env.program.v[:] = v_des
        env.program.s[:] = 0.0
        sp = []
        for _ in range(int(6 * env.cfg.control_hz)):
            env.step(np.zeros(4))
            if env.t > 4:
                sp.append(np.linalg.norm(env.car_state()[2][:2]))
        car.append([v_des, float(np.mean(sp))])
    radii = []
    for delta in [0.1, 0.2, 0.3]:
        env.reset(Scenario("cruise", 0))
        env.program.v[:] = 1.0
        env.program.s[:] = delta
        pts = []
        for _ in range(int(12 * env.cfg.control_hz)):
            env.step(np.zeros(4))
            if env.t > 4:
                pts.append(env.car_state()[0][:2])
        P = np.array(pts)
        # algebraic circle fit
        A = np.c_[2 * P, np.ones(len(P))]
        b = (P**2).sum(1)
        cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
        r = np.sqrt(c + cx**2 + cy**2)
        radii.append([delta, float(r), float(WHEELBASE / np.tan(delta))])
    out["car"] = dict(speed_cmd_vs_measured=car, wheel_radius_used=WHEEL_R, turning_radius_delta_measured_bicycle=radii)

    # ---------------------------------------------------------------- detector accuracy
    ex = Expert(env.cfg)
    errs, sizes, mosaic = [], [], []
    H, W = env.cfg.scene.cam_height, env.cfg.scene.cam_width
    for fam in ALL_FAMILIES:
        obs = env.reset(Scenario(fam, 1, duration=20))
        k = 0
        while not env.done:
            det = obs["det"]
            geo = env.geometric_detection()
            if det[5] > 0.5 and geo[5] > 0.5:
                errs.append([(det[0] - geo[0]) * W / 2, (det[1] - geo[1]) * H / 2])
                sizes.append([det[2], np.linalg.norm(env.car_state()[0] - env.drone_state()[0])])
            if k in (60, 250) and len(mosaic) < 18:
                img = obs["image"].copy()
                if det[5] > 0.5:
                    cx, cy = (det[0] + 1) / 2 * W, (det[1] + 1) / 2 * H
                    bw, bh = det[3] * W, det[4] * H
                    cv2.rectangle(img, (int(cx - bw / 2) - 1, int(cy - bh / 2) - 1), (int(cx + bw / 2) + 1, int(cy + bh / 2) + 1), (40, 255, 80), 1)
                mosaic.append((fam, img))
            obs, _ = env.step(ex(env.privileged()))
            k += 1
    E = np.array(errs)
    S = np.array(sizes)
    out["detector"] = dict(
        n=len(E),
        mean_abs_err_px=np.abs(E).mean(0).round(3).tolist(),
        bias_px=E.mean(0).round(3).tolist(),
        std_px=E.std(0).round(3).tolist(),
        corr_size_vs_inverse_distance=float(np.corrcoef(S[:, 0], 1 / S[:, 1])[0, 1]),
    )
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(E[:, 0], 60, alpha=0.7, label="u (horizontal)")
    ax[0].hist(E[:, 1], 60, alpha=0.7, label="v (vertical)")
    ax[0].set_xlabel("detector centroid - projected car centre [px]")
    ax[0].legend()
    ax[0].set_title("Detector vs. ground-truth projection")
    ax[1].scatter(1 / S[:, 1], S[:, 0], s=2, alpha=0.3)
    ax[1].set_xlabel("1 / true distance [1/m]")
    ax[1].set_ylabel("blob size feature")
    ax[1].set_title(f"Size cue vs inverse distance (r={out['detector']['corr_size_vs_inverse_distance']:.3f})")
    fig.tight_layout()
    fig.savefig(CHECKS / "detector_accuracy.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(3, 6, figsize=(15, 6.2))
    for a, (fam, img) in zip(axs.flat, mosaic):
        a.imshow(img)
        a.set_title(fam, fontsize=9)
        a.axis("off")
    fig.suptitle("Onboard camera (160x120, gimbal-stabilised) with colour-blob detections")
    fig.tight_layout()
    fig.savefig(CHECKS / "onboard_mosaic.png", dpi=130)
    plt.close(fig)

    with open(CHECKS / "sim_checks.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
