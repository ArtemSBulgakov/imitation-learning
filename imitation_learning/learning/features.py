"""Learner observation pipeline.

Per-frame feature (what a real drone would have, no privileged information):
    det(6)      colour-blob detection of the car [u, v, size, bw, bh, valid]
    proprio(9)  velocity in heading frame(3), gyro(3), gravity xy in body(2), altitude(1)
    prev_act(4) previous high-level command (optional; see causal-confusion ablation)

History: the policy input is the stack of the last K frames (stride s), which lets a
feed-forward network infer target motion (velocity) from a sequence of detections.
Corruptions (noise, dropout, latency) are applied online, i.e. to what the learner
actually sees during closed-loop execution.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from imitation_learning.perception.detector import DET_DIM
from imitation_learning.sim.env import ACT_DIM, PROPRIO_DIM

RAW_DIM = DET_DIM + PROPRIO_DIM + ACT_DIM  # 19 stored per frame


@dataclass(frozen=True)
class ObsConfig:
    history: int = 4
    stride: int = 2
    use_prev_action: bool = False
    drop_velocity: bool = False  # hide the velocity estimate (tests the "copycat" shortcut)
    # online corruptions (evaluation-time robustness experiments)
    pix_noise: float = 0.0  # std of u, v noise in normalised image units (1.0 = half image)
    size_noise: float = 0.0  # relative std of the size cues
    dropout: float = 0.0  # probability that the detection is missed in a frame
    vel_noise: float = 0.0  # std of the velocity-estimate noise [m/s]

    @property
    def columns(self) -> np.ndarray:
        cols = list(range(DET_DIM + PROPRIO_DIM + (ACT_DIM if self.use_prev_action else 0)))
        if self.drop_velocity:
            cols = [c for c in cols if c not in (DET_DIM, DET_DIM + 1, DET_DIM + 2)]
        return np.array(cols)

    @property
    def frame_dim(self) -> int:
        return len(self.columns)

    @property
    def dim(self) -> int:
        return self.history * self.frame_dim

    def clean(self) -> ObsConfig:
        return ObsConfig(self.history, self.stride, self.use_prev_action, self.drop_velocity)


def corrupt(det: np.ndarray, proprio: np.ndarray, cfg: ObsConfig, rng: np.random.Generator):
    det = det.copy()
    proprio = proprio.copy()
    if det[5] > 0.5:
        if cfg.dropout > 0 and rng.random() < cfg.dropout:
            det[:] = 0.0
        else:
            if cfg.pix_noise > 0:
                det[:2] += rng.normal(0, cfg.pix_noise, 2)
            if cfg.size_noise > 0:
                det[2:5] *= 1 + rng.normal(0, cfg.size_noise, 3)
    if cfg.vel_noise > 0:
        proprio[:3] += rng.normal(0, cfg.vel_noise, 3)
    return det, proprio


def select_frame(raw: np.ndarray, cfg: ObsConfig) -> np.ndarray:
    """raw (..., 19) -> (..., frame_dim)."""
    return raw[..., cfg.columns]


def stack_history(raw_episode: np.ndarray, cfg: ObsConfig) -> np.ndarray:
    """(T, 19) stored frames of ONE episode -> (T, K*frame_dim) policy inputs (no cross-episode leakage)."""
    f = select_frame(raw_episode, cfg)
    T = len(f)
    idx = np.arange(T)[:, None] - cfg.stride * np.arange(cfg.history)[None, :]
    idx = np.clip(idx, 0, T - 1)
    return f[idx].reshape(T, -1).astype(np.float32)


class HistoryBuffer:
    """Online counterpart of stack_history()."""

    def __init__(self, cfg: ObsConfig):
        self.cfg = cfg
        self.buf: deque = deque(maxlen=(cfg.history - 1) * cfg.stride + 1)

    def reset(self):
        self.buf.clear()

    def push(self, raw_frame: np.ndarray) -> np.ndarray:
        f = select_frame(raw_frame, self.cfg)
        if not self.buf:
            for _ in range(self.buf.maxlen):
                self.buf.append(f)
        self.buf.append(f)
        frames = list(self.buf)
        out = [frames[-1 - j * self.cfg.stride] for j in range(self.cfg.history)]
        return np.concatenate(out).astype(np.float32)
