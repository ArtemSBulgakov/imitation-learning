"""Interactive real-time demo in the MuJoCo viewer.

    uv run mjpython -m imitation_learning.scripts.live_demo                    # cycles expert -> BC -> DART -> DAgger
    uv run mjpython -m imitation_learning.scripts.live_demo --policy dagger --family figure8 --seed 5004

(on macOS the passive viewer requires `mjpython`; on Linux plain `python` works)

Keys (in the viewer window):
    N  next controller        R  restart scenario      F  next target-motion family
    1/2/3/4  expert / BC / DART / DAgger
Mouse: rotate / zoom as usual; the camera tracks the drone.
Overlay: bottom-right = onboard camera with the colour-blob detection (green box),
yellow line = car path, blue line = drone path, green sphere = expert's desired point.
"""

from __future__ import annotations

import argparse
import pickle
import threading
import time

import cv2
import mujoco
import mujoco.viewer
import numpy as np

from imitation_learning.control.expert import Expert
from imitation_learning.learning.features import HistoryBuffer, ObsConfig
from imitation_learning.learning.policies import load_policy
from imitation_learning.paths import MODELS
from imitation_learning.sim.env import EnvConfig, FollowEnv
from imitation_learning.sim.scenarios import ALL_FAMILIES, Scenario

CONTROLLERS = ["expert", "bc", "dart", "dagger"]
TITLES = {
    "expert": "EXPERT (privileged state)",
    "bc": "Behaviour Cloning (MLP)",
    "dart": "BC + DART noise injection (MLP)",
    "dagger": "DAgger (MLP)",
}
OBS = ObsConfig(history=4, stride=2)


class Demo:
    def __init__(self, args):
        self.args = args
        self.env = FollowEnv(EnvConfig())
        self.expert = Expert(self.env.cfg)
        self.policies = {}
        for k in ("bc", "dart", "dagger"):
            with open(MODELS / f"main__mlp_{k}_s{args.model_seed}.pkl", "rb") as f:
                self.policies[k] = load_policy(pickle.load(f))
        self.ctrl_idx = CONTROLLERS.index(args.policy) if args.policy != "all" else 0
        self.family = args.family
        self.seed = args.seed
        self.cmd = None
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ keys
    def key(self, keycode):
        c = chr(keycode) if 32 <= keycode < 127 else ""
        with self.lock:
            if c == "N":
                self.cmd = ("ctrl", (self.ctrl_idx + 1) % 4)
            elif c == "R":
                self.cmd = ("restart", None)
            elif c == "F":
                self.cmd = ("family", ALL_FAMILIES[(ALL_FAMILIES.index(self.family) + 1) % len(ALL_FAMILIES)])
            elif c in "1234" and c:
                self.cmd = ("ctrl", int(c) - 1)

    # ------------------------------------------------------------------ drawing
    def draw_scene(self, v, drone_trail, car_trail, p_des):
        scn = v.user_scn
        scn.ngeom = 0

        def line(a, b, rgba, w):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, w, a, b)
            scn.ngeom += 1

        for tr, col in ((drone_trail, (0.2, 0.55, 1.0, 1)), (car_trail, (1.0, 0.8, 0.1, 1))):
            pts = tr[-300::3]
            for i in range(1, len(pts)):
                line(pts[i - 1], pts[i], col, 3)
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.08, 0, 0]), p_des, np.eye(3).ravel(), np.array([0.1, 1, 0.3, 0.6], np.float32))
        scn.ngeom += 1

    def onboard(self, img, det, scale=3):
        h, w = img.shape[:2]
        im = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        if det[5] > 0.5:
            cx, cy = (det[0] + 1) / 2 * im.shape[1], (det[1] + 1) / 2 * im.shape[0]
            bw, bh = det[3] * im.shape[1], det[4] * im.shape[0]
            cv2.rectangle(im, (int(cx - bw / 2) - 3, int(cy - bh / 2) - 3), (int(cx + bw / 2) + 3, int(cy + bh / 2) + 3), (40, 255, 80), 2)
            cv2.drawMarker(im, (int(cx), int(cy)), (40, 255, 80), cv2.MARKER_CROSS, 14, 2)
        else:
            cv2.putText(im, "NO DETECTION", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 60, 60), 2, cv2.LINE_AA)
        cv2.drawMarker(im, (im.shape[1] // 2, im.shape[0] // 2), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 12, 1)
        return np.ascontiguousarray(cv2.copyMakeBorder(im, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255)))

    # ------------------------------------------------------------------ main loop
    def run(self):
        env = self.env
        with mujoco.viewer.launch_passive(env.model, env.data, key_callback=self.key, show_left_ui=False, show_right_ui=False) as v:
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            v.cam.trackbodyid = env.drone_body
            v.cam.distance = 6.0
            v.cam.elevation = -22
            v.cam.azimuth = 150
            while v.is_running():
                ctrl = CONTROLLERS[self.ctrl_idx]
                sc = Scenario(self.family, self.seed, self.args.duration)
                with v.lock():
                    obs = env.reset(sc)
                hist = HistoryBuffer(OBS)
                prev = np.zeros(4, np.float32)
                drone_trail, car_trail = [], []
                t_wall = time.perf_counter()
                result = None
                while v.is_running():
                    with self.lock:
                        cmd, self.cmd = self.cmd, None
                    if cmd:
                        if cmd[0] == "ctrl":
                            self.ctrl_idx = cmd[1]
                        elif cmd[0] == "family":
                            self.family = cmd[1]
                        break
                    s = env.privileged()
                    raw = np.concatenate([obs["det"], obs["proprio"], prev]).astype(np.float32)
                    x = hist.push(raw)
                    a = self.expert(s) if ctrl == "expert" else self.policies[ctrl](x)
                    prev = np.asarray(a, np.float32)
                    if not env.done:
                        with v.lock():
                            obs, info = env.step(a)
                        drone_trail.append(env.drone_state()[0])
                        car_trail.append(env.car_state()[0] * np.array([1, 1, 0]) + np.array([0, 0, 0.03]))
                    elif result is None:
                        result = "SUCCESS - 30 s without losing the car" if not env.fail_reason else f"FAILURE: {env.fail_reason}"
                        t_end = time.perf_counter()
                    # overlays
                    self.draw_scene(v, drone_trail, car_trail, env.desired_point())
                    img = self.onboard(env.last_image, obs["det"])
                    vp = v.viewport
                    if vp is not None and vp.width > img.shape[1] + 20:
                        rect = mujoco.MjrRect(vp.width - img.shape[1] - 10, 10, img.shape[1], img.shape[0])
                        v.set_images((rect, img))
                    status = result or ("target locked" if info["seen"] > 0.5 else "TARGET LOST")
                    v.set_texts(
                        [
                            (
                                mujoco.mjtFontScale.mjFONTSCALE_200,
                                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                f"{TITLES[ctrl]}\nscenario\ntime\ndistance to car\nerror to desired point\ncar speed\nstatus",
                                f"\n{self.family} #{self.seed}{' (OOD)' if sc.is_ood else ''}\n{env.t:5.1f} s\n{info['dist_h']:.2f} m\n{info['pos_err']:.2f} m\n{info['car_speed']:.1f} m/s\n{status}",
                            ),
                            (
                                mujoco.mjtFontScale.mjFONTSCALE_150,
                                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                "keys: 1-4 expert/BC/DART/DAgger   N next   R restart   F next family",
                                "",
                            ),
                        ]
                    )
                    v.sync()
                    # real time
                    t_wall += env.n_sub * env.dt / self.args.speed
                    dt = t_wall - time.perf_counter()
                    if dt > 0:
                        time.sleep(dt)
                    if result is not None and time.perf_counter() - t_end > 2.5:
                        if self.args.policy == "all":
                            self.ctrl_idx = (self.ctrl_idx + 1) % 4
                        break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="all", choices=CONTROLLERS + ["all"])
    ap.add_argument("--family", default="arcs", choices=ALL_FAMILIES)
    ap.add_argument("--seed", type=int, default=5009, help="scenario seed (test seeds: 5000-5011)")
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    Demo(ap.parse_args()).run()


if __name__ == "__main__":
    main()
