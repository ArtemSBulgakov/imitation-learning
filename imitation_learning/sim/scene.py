"""MJCF scene: Skydio X2 quadrotor (MuJoCo Menagerie) + MuSHR race car (UW PRL).

The scene is generated as an XML string so that asset paths are absolute and
camera parameters can be changed from the config without editing files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
X2_DIR = ASSETS / "skydio_x2" / "assets"
CAR_DIR = ASSETS / "mushr_car" / "meshes"


@dataclass
class SceneConfig:
    timestep: float = 0.005
    cam_pitch_deg: float = 40.0  # onboard camera pitched down
    gimbal: bool = True  # 2-axis stabilised gimbal (roll/pitch compensated), like the real X2
    cam_fovy_deg: float = 60.0
    cam_width: int = 160
    cam_height: int = 120
    car_rgba: tuple = (0.85, 0.05, 0.05, 1.0)
    floor_half: float = 200.0
    offwidth: int = 1280
    offheight: int = 720
    car_mesh_hq: bool = False  # full 200k-face chassis (videos) vs 16k-face decimated (fast)


def _drone_xml(cfg: SceneConfig) -> str:
    th = np.deg2rad(cfg.cam_pitch_deg)
    # camera: image right = -y_body, image up = (sin th, 0, cos th) -> looks along (cos th, 0, -sin th)
    xy = f"0 -1 0 {np.sin(th):.5f} 0 {np.cos(th):.5f}"
    return f"""
    <body name="x2" pos="0 0 1.5" childclass="x2">
      <freejoint name="x2_free"/>
      <site name="imu" pos="0 0 .02"/>
      <camera name="drone_cam" pos="0.17 0 0.0" xyaxes="{xy}" fovy="{cfg.cam_fovy_deg}"/>
      <geom material="x2_mat" mesh="X2_lowpoly" class="x2_visual" quat="0 0 1 1"/>
      <geom class="x2_collision" size=".06 .027 .02" pos=".04 0 .02"/>
      <geom class="x2_collision" size=".06 .027 .02" pos=".04 0 .06"/>
      <geom class="x2_collision" size=".05 .027 .02" pos="-.07 0 .065"/>
      <geom class="x2_collision" size=".023 .017 .01" pos="-.137 .008 .065" quat="1 0 0 1"/>
      <geom name="rotor1" class="x2_rotor" pos="-.14 -.18 .05" mass=".25"/>
      <geom name="rotor2" class="x2_rotor" pos="-.14 .18 .05" mass=".25"/>
      <geom name="rotor3" class="x2_rotor" pos=".14 .18 .08" mass=".25"/>
      <geom name="rotor4" class="x2_rotor" pos=".14 -.18 .08" mass=".25"/>
      <geom size=".16 .04 .02" pos="0 0 0.02" type="ellipsoid" mass=".325" class="x2_visual" material="invisible"/>
      <site name="thrust1" pos="-.14 -.18 .05"/>
      <site name="thrust2" pos="-.14 .18 .05"/>
      <site name="thrust3" pos=".14 .18 .08"/>
      <site name="thrust4" pos=".14 -.18 .08"/>
    </body>"""


def _car_xml(cfg: SceneConfig) -> str:
    r, g, b, a = cfg.car_rgba
    return f"""
    <body name="car" pos="0 0 0.0">
      <freejoint name="car_free"/>
      <geom name="car_chassis" pos="0 0 0.094655" type="mesh" mesh="mushr_base" mass="3.542137"
            rgba="{r} {g} {b} {a}" contype="0" conaffinity="0" group="1"/>
      <geom name="car_hull" type="box" size="0.2 0.09 0.05" pos="-0.01 0 0.12" mass="0" contype="2" conaffinity="1" group="3"/>
      <geom name="car_lidar" pos="-0.035325 0 0.202405" type="mesh" mass="0.180" mesh="mushr_lidar"
            rgba="0.12 0.12 0.12 1" contype="0" conaffinity="0"/>
      <geom name="car_cam" size="0.012525 0.045 0.0125" pos="0.0123949 0 0.162178" mass="0.072" type="box"
            rgba="0.1 0.1 0.1 1" contype="0" conaffinity="0"/>
      <site name="car_center" pos="0 0 0.12"/>
      <light name="sun" mode="trackcom" directional="true" pos="0 0 20" dir="-0.35 0.25 -1" diffuse="0.65 0.65 0.62" castshadow="true"/>
      <body name="car_steer" pos="0.1385 0 0.0488">
        <joint class="car_steering" name="car_steer"/>
        <geom type="sphere" size="0.01" mass="0.01" contype="0" conaffinity="0" rgba="0 0 0 0"/>
      </body>
      <body name="car_wheel_fl" pos="0.1385 0.115 0.0488">
        <joint class="car_steering" name="car_wheel_fl_steering"/>
        <joint class="car_throttle" name="car_wheel_fl_throttle"/>
        <geom class="car_wheel"/>
        <geom class="car_wheel_vis"/>
      </body>
      <body name="car_wheel_fr" pos="0.1385 -0.115 0.0488">
        <joint class="car_steering" name="car_wheel_fr_steering"/>
        <joint class="car_throttle" name="car_wheel_fr_throttle"/>
        <geom class="car_wheel"/>
        <geom class="car_wheel_vis"/>
      </body>
      <body name="car_wheel_bl" pos="-0.158 0.115 0.0488">
        <joint class="car_throttle" name="car_wheel_bl_throttle"/>
        <geom class="car_wheel"/>
        <geom class="car_wheel_vis"/>
      </body>
      <body name="car_wheel_br" pos="-0.158 -0.115 0.0488">
        <joint class="car_throttle" name="car_wheel_br_throttle"/>
        <geom class="car_wheel"/>
        <geom class="car_wheel_vis"/>
      </body>
    </body>"""


def scene_xml(cfg: SceneConfig | None = None) -> str:
    cfg = cfg or SceneConfig()
    F = cfg.floor_half
    return f"""
<mujoco model="drone_follow">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{cfg.timestep}" density="1.225" viscosity="1.8e-5" integrator="implicitfast"/>
  <size memory="20M"/>
  <visual>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.45 0.45 0.45" specular="0.05 0.05 0.05"/>
    <quality shadowsize="4096" offsamples="4"/>
    <map znear="0.01" zfar="300" haze="0.5" shadowclip="0.25"/>
    <global offwidth="{cfg.offwidth}" offheight="{cfg.offheight}" azimuth="-120" elevation="-25"/>
    <rgba haze="0.70 0.80 0.92 1"/>
  </visual>

  <default>
    <default class="x2">
      <geom mass="0"/>
      <motor ctrlrange="0 13"/>
      <mesh scale="0.01 0.01 0.01"/>
      <default class="x2_visual">
        <geom group="2" type="mesh" contype="0" conaffinity="0"/>
      </default>
      <default class="x2_collision">
        <geom group="3" type="box" contype="4" conaffinity="1"/>
        <default class="x2_rotor">
          <geom type="ellipsoid" size=".13 .13 .01"/>
        </default>
      </default>
      <site group="5"/>
    </default>
    <default class="car_wheel">
      <geom fitscale="1.2" type="ellipsoid" friction="2 0.005 0.0001" contype="2" conaffinity="1"
            mesh="mushr_wheel" mass="0.498952" group="3"/>
    </default>
    <default class="car_wheel_vis">
      <geom type="mesh" mesh="mushr_wheel" contype="0" conaffinity="0" group="1" mass="0" rgba="0.08 0.08 0.08 1"/>
    </default>
    <default class="car_steering">
      <joint type="hinge" axis="0 0 1" limited="true" frictionloss="0.01" damping="0.001" armature="0.0002" range="-0.38 0.38"/>
    </default>
    <default class="car_throttle">
      <joint type="hinge" axis="0 1 0" frictionloss="0.001" damping="0.01" armature="0.01" limited="false"/>
    </default>
  </default>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.55 0.72 0.92" rgb2="0.95 0.97 1.0" width="512" height="3072"/>
    <texture type="2d" name="ground" builtin="checker" mark="edge" rgb1="0.36 0.45 0.33" rgb2="0.31 0.40 0.29"
             markrgb="0.55 0.60 0.52" width="512" height="512"/>
    <material name="ground" texture="ground" texuniform="true" texrepeat="1 1" reflectance="0.05"/>
    <texture type="2d" name="x2_tex" file="{X2_DIR / 'X2_lowpoly_texture_SpinningProps_1024.png'}"/>
    <material name="x2_mat" texture="x2_tex"/>
    <material name="invisible" rgba="0 0 0 0"/>
    <mesh name="X2_lowpoly" class="x2" file="{X2_DIR / 'X2_lowpoly.obj'}"/>
    <mesh name="mushr_base" file="{CAR_DIR / ('mushr_base_nano.stl' if cfg.car_mesh_hq else 'mushr_base_nano_lowpoly.stl')}"/>
    <mesh name="mushr_wheel" file="{CAR_DIR / 'mushr_wheel.stl'}"/>
    <mesh name="mushr_lidar" file="{CAR_DIR / 'mushr_ydlidar.stl'}"/>
  </asset>

  <worldbody>
    <geom name="floor" type="plane" size="{F} {F} 0.1" material="ground" friction="0.8 0.005 0.0001" contype="1" conaffinity="7"/>
    {_drone_xml(cfg)}
    {_car_xml(cfg)}
  </worldbody>

  <actuator>
    <motor class="x2" name="thrust1" site="thrust1" gear="0 0 1 0 0 -.0201"/>
    <motor class="x2" name="thrust2" site="thrust2" gear="0 0 1 0 0 .0201"/>
    <motor class="x2" name="thrust3" site="thrust3" gear="0 0 1 0 0 -.0201"/>
    <motor class="x2" name="thrust4" site="thrust4" gear="0 0 1 0 0 .0201"/>
    <position class="car_steering" kp="25.0" name="car_steer" joint="car_steer"/>
    <velocity kv="20" name="car_throttle" tendon="car_throttle" forcelimited="true" forcerange="-8 8"/>
  </actuator>

  <equality>
    <joint joint1="car_wheel_fl_steering" joint2="car_steer" polycoef="0 1 0.375 0.140625 -0.0722656"/>
    <joint joint1="car_wheel_fr_steering" joint2="car_steer" polycoef="0 1 -0.375 0.140625 0.0722656"/>
  </equality>

  <tendon>
    <fixed name="car_throttle">
      <joint joint="car_wheel_fl_throttle" coef="0.25"/>
      <joint joint="car_wheel_fr_throttle" coef="0.25"/>
      <joint joint="car_wheel_bl_throttle" coef="0.25"/>
      <joint joint="car_wheel_br_throttle" coef="0.25"/>
    </fixed>
  </tendon>

  <sensor>
    <gyro name="body_gyro" site="imu"/>
    <accelerometer name="body_linacc" site="imu"/>
  </sensor>
</mujoco>
"""


_MODEL_CACHE: dict = {}


def build_model(cfg: SceneConfig | None = None) -> mujoco.MjModel:
    cfg = cfg or SceneConfig()
    key = repr(cfg)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = mujoco.MjModel.from_xml_string(scene_xml(cfg))
    return _MODEL_CACHE[key]
