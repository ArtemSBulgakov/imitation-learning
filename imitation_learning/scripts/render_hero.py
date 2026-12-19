"""High-quality stills for the presentation (full-resolution car mesh, shadows, 1920x1080)."""

from __future__ import annotations

import imageio.v2 as imageio
import mujoco
import numpy as np

from imitation_learning.control.expert import Expert
from imitation_learning.paths import FIGS
from imitation_learning.sim.env import EnvConfig, FollowEnv
from imitation_learning.sim.scenarios import Scenario
from imitation_learning.sim.scene import SceneConfig


def main():
    cfg = EnvConfig(scene=SceneConfig(car_mesh_hq=True, offwidth=1920, offheight=1080))
    env = FollowEnv(cfg)
    ex = Expert(cfg)
    r = mujoco.Renderer(env.model, 1080, 1920)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    shots = {
        "hero_wide.png": (Scenario("slalom", 5003), 9.0, dict(dist=4.6, az=35, el=-14, w=0.55)),
        "hero_close.png": (Scenario("arcs", 5001), 12.0, dict(dist=3.2, az=-60, el=-10, w=0.4)),
        "hero_top.png": (Scenario("circle", 5002), 14.0, dict(dist=7.5, az=10, el=-60, w=0.5)),
    }
    for name, (sc, t_snap, c) in shots.items():
        env.reset(sc)
        while env.t < t_snap:
            env.step(ex(env.privileged()))
        p, R, _, _ = env.drone_state()
        pc, _, _ = env.car_state()
        yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        cam.lookat[:] = c["w"] * pc + (1 - c["w"]) * p
        cam.distance = c["dist"]
        cam.azimuth = yaw + c["az"]
        cam.elevation = c["el"]
        r.update_scene(env.data, camera=cam)
        imageio.imwrite(FIGS / name, r.render())
        # matching onboard view (upscaled)
        img = env.render_onboard()
        imageio.imwrite(FIGS / name.replace(".png", "_onboard.png"), np.kron(img, np.ones((4, 4, 1), np.uint8)))
        print("saved", name)


if __name__ == "__main__":
    main()
