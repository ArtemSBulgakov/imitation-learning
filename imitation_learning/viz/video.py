"""Video rendering: cinematic chase camera + onboard camera inset + HUD."""

from __future__ import annotations

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from imitation_learning.control.expert import Expert
from imitation_learning.rollout import RolloutSpec, run_episode
from imitation_learning.sim.env import EnvConfig, FollowEnv
from imitation_learning.sim.scene import SceneConfig

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _font(size, bold=False):
    """A TrueType font with Cyrillic glyphs (DejaVu ships with matplotlib -> works on any OS)."""
    from matplotlib import font_manager
    from PIL import ImageFont

    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


class VideoRecorder:
    def __init__(self, env: FollowEnv, width=1280, height=720, title="", inset_scale=2.4, trail=True, lang="en"):
        self.lang = lang
        self.env = env
        self.W, self.H = width, height
        self.r = mujoco.Renderer(env.model, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.title = title
        self.inset_scale = inset_scale
        self.frames: list[np.ndarray] = []
        self.az = None
        self.trail = trail
        self.drone_trail: list[np.ndarray] = []
        self.car_trail: list[np.ndarray] = []
        self.opt = mujoco.MjvOption()

    def _add_trail(self, scn, pts, rgba, width=3.0):
        for i in range(1, len(pts)):
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, pts[i - 1], pts[i])
            scn.ngeom += 1

    def __call__(self, env, obs, info, a, a_exp, use_exp):
        p, R, _, _ = env.drone_state()
        pc, _, _ = env.car_state()
        yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        target_az = yaw + 30.0
        if self.az is None:
            self.az = target_az
        d = (target_az - self.az + 180) % 360 - 180
        self.az += 0.04 * d
        self.cam.lookat[:] = 0.6 * pc + 0.4 * p
        self.cam.distance = 6.5
        self.cam.azimuth = self.az
        self.cam.elevation = -24
        self.drone_trail.append(p.copy())
        self.car_trail.append(pc.copy() * np.array([1, 1, 0]) + np.array([0, 0, 0.02]))
        self.r.update_scene(env.data, camera=self.cam, scene_option=self.opt)
        if self.trail:
            self._add_trail(self.r.scene, self.drone_trail[-160::2], (0.15, 0.55, 1.0, 1.0))
            self._add_trail(self.r.scene, self.car_trail[-160::2], (1.0, 0.75, 0.1, 1.0))
        frame = self.r.render().copy()

        # onboard inset with detection overlay
        img = obs["image"] if obs.get("image") is not None else env.render_onboard()
        h0, w0 = img.shape[:2]
        s = self.inset_scale
        ins = cv2.resize(img, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_NEAREST)
        det = obs["det"]
        if det[5] > 0.5:
            cx = (det[0] + 1) / 2 * ins.shape[1]
            cy = (det[1] + 1) / 2 * ins.shape[0]
            bw, bh = det[3] * ins.shape[1], det[4] * ins.shape[0]
            cv2.rectangle(ins, (int(cx - bw / 2) - 3, int(cy - bh / 2) - 3), (int(cx + bw / 2) + 3, int(cy + bh / 2) + 3), (40, 255, 80), 2)
            cv2.drawMarker(ins, (int(cx), int(cy)), (40, 255, 80), cv2.MARKER_CROSS, 12, 2)
        cv2.drawMarker(ins, (ins.shape[1] // 2, ins.shape[0] // 2), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 10, 1)
        ins = cv2.copyMakeBorder(ins, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        y0, x0 = self.H - ins.shape[0] - 16, self.W - ins.shape[1] - 16
        frame[y0 : y0 + ins.shape[0], x0 : x0 + ins.shape[1]] = ins
        if self.lang == "ru":
            frame = self._hud_ru(frame, env, info, x0, y0)
        else:
            cv2.putText(frame, "onboard camera + detector", (x0, y0 - 8), FONT, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

            # HUD
            overlay = frame.copy()
            cv2.rectangle(overlay, (12, 12), (470, 150), (15, 20, 30), -1)
            frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
            col = (255, 255, 255)
            cv2.putText(frame, self.title, (24, 42), FONT, 0.8, (255, 210, 80), 2, cv2.LINE_AA)
            cv2.putText(frame, f"t = {info['t']:5.1f} s   scenario: {env.scenario.family}", (24, 72), FONT, 0.6, col, 1, cv2.LINE_AA)
            cv2.putText(frame, f"distance {info['dist_h']:4.2f} m   pos.err {info['pos_err']:4.2f} m", (24, 98), FONT, 0.6, col, 1, cv2.LINE_AA)
            seen = "TARGET LOCKED" if info["seen"] > 0.5 else "TARGET LOST"
            cv2.putText(frame, f"car {info['car_speed']:3.1f} m/s   {seen}", (24, 124), FONT, 0.6, (80, 255, 120) if info["seen"] > 0.5 else (255, 80, 80), 1, cv2.LINE_AA)
            if env.done and env.fail_reason:
                cv2.putText(frame, f"FAILURE: {env.fail_reason}", (self.W // 2 - 160, self.H // 2), FONT, 1.4, (255, 60, 60), 3, cv2.LINE_AA)
        self.frames.append(frame)

    FAIL_RU = {"crash": "падение", "lost": "цель потеряна", "far": "слишком далеко", "flip": "переворот"}

    def _hud_ru(self, frame, env, info, x0, y0):
        from PIL import Image, ImageDraw

        f_title, f, f_big = _font(34, True), _font(26), _font(60, True)
        im = Image.fromarray(frame)
        d = ImageDraw.Draw(im, "RGBA")
        d.rectangle([12, 12, 430, 170], fill=(255, 255, 255, 215))
        d.text((26, 22), self.title, font=f_title, fill=(20, 20, 20))
        d.text((26, 68), f"время  {info['t']:4.1f} с", font=f, fill=(40, 40, 40))
        d.text((26, 100), f"до машины  {info['dist_h']:.1f} м", font=f, fill=(40, 40, 40))
        seen = info["seen"] > 0.5
        d.text((26, 132), "машина в кадре" if seen else "машина потеряна", font=f, fill=(30, 130, 60) if seen else (200, 30, 30))
        d.text((x0, y0 - 32), "бортовая камера", font=f, fill=(255, 255, 255))
        if env.done and env.fail_reason:
            txt = f"ПРОВАЛ: {self.FAIL_RU.get(env.fail_reason, env.fail_reason)}"
            w = d.textlength(txt, font=f_big)
            d.text(((self.W - w) / 2, self.H / 2 - 40), txt, font=f_big, fill=(220, 30, 30), stroke_width=3, stroke_fill=(255, 255, 255))
        return np.asarray(im)

    def save(self, path, fps=20, hold_last=20):
        frames = self.frames + [self.frames[-1]] * hold_last
        imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=7, macro_block_size=8)


def record(spec: RolloutSpec, policy, path, title, env_cfg: EnvConfig | None = None, hq=False, width=1280, height=720):
    cfg = env_cfg or EnvConfig()
    if hq:
        sc = cfg.scene
        cfg = EnvConfig(**{**cfg.__dict__, "scene": SceneConfig(**{**sc.__dict__, "car_mesh_hq": True})})
    env = FollowEnv(cfg)
    rec = VideoRecorder(env, width, height, title)
    ep = run_episode(env, Expert(cfg), spec, policy, callback=rec)
    rec.save(path)
    return ep, rec
