"""Target (car) motion programs.

Each scenario is a reproducible (family, seed) pair that generates a desired speed
and steering-angle profile for the MuSHR car. The car itself is fully simulated
(Ackermann steering, wheel-ground friction), so its actual trajectory also
contains physical effects such as wheel slip and acceleration limits.

Training families ("in-distribution", ID) and test-only families
("out-of-distribution", OOD) are disjoint. OOD families contain tighter turns,
faster switching and higher speeds than anything seen in the demonstrations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WHEELBASE = 0.2965  # MuSHR: front axle x=0.1385, rear axle x=-0.158
STEER_MAX = 0.38
A_LAT = 4.0  # max lateral acceleration of the car [m/s^2] (prevents roll-over)

TRAIN_FAMILIES = ("cruise", "arcs", "slalom", "circle", "stopgo")
OOD_FAMILIES = ("figure8", "zigzag", "sprint", "chaos")
ALL_FAMILIES = TRAIN_FAMILIES + OOD_FAMILIES


@dataclass(frozen=True)
class Scenario:
    family: str
    seed: int
    duration: float = 30.0

    @property
    def is_ood(self) -> bool:
        return self.family in OOD_FAMILIES


def _segments(rng, duration, dur_range, sampler):
    t, out = 0.0, []
    while t < duration + 5:
        d = rng.uniform(*dur_range)
        out.append((t, t + d, *sampler()))
        t += d
    return out


def _piecewise(ts, segs):
    v = np.zeros_like(ts)
    s = np.zeros_like(ts)
    for t0, t1, vv, ss in segs:
        m = (ts >= t0) & (ts < t1)
        v[m] = vv
        s[m] = ss
    return v, s


def _rate_limit(x, dt, up, down=None):
    down = up if down is None else down
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        d = np.clip(x[i] - y[i - 1], -down * dt, up * dt)
        y[i] = y[i - 1] + d
    return y


class CarProgram:
    """Pre-computes (v_des, steer_des) on a fine time grid."""

    dt = 0.05

    def __init__(self, sc: Scenario):
        rng = np.random.default_rng(10_000 + sc.seed * 97 + ALL_FAMILIES.index(sc.family))
        T = sc.duration + 5.0
        ts = np.arange(0.0, T, self.dt)
        f = sc.family
        acc, dec, srate = 1.5, 3.0, 0.8

        if f == "cruise":
            v, s = _piecewise(ts, _segments(rng, T, (3, 7), lambda: (rng.uniform(0.8, 2.0), rng.uniform(-0.06, 0.06))))
        elif f == "arcs":
            v, s = _piecewise(ts, _segments(rng, T, (2, 5), lambda: (rng.uniform(0.6, 2.0), rng.uniform(-0.2, 0.2))))
        elif f == "slalom":
            v, _ = _piecewise(ts, _segments(rng, T, (6, 10), lambda: (rng.uniform(0.8, 1.8), 0.0)))
            A, P, ph = rng.uniform(0.12, 0.22), rng.uniform(3.0, 6.0), rng.uniform(0, 2 * np.pi)
            s = A * np.sin(2 * np.pi * ts / P + ph)
        elif f == "circle":
            sign = rng.choice([-1, 1])
            v, s = _piecewise(
                ts, _segments(rng, T, (8, 15), lambda: (rng.uniform(0.6, 1.6), rng.uniform(0.12, 0.2)))
            )
            flips = np.cumsum(np.r_[0, np.diff(s) != 0]) % 2
            s = s * sign * np.where(flips == 0, 1, -1)
        elif f == "stopgo":
            state = {"go": False}

            def samp():
                state["go"] = not state["go"]
                return (rng.uniform(0.8, 2.0) if state["go"] else 0.0, rng.uniform(-0.15, 0.15))

            v, s = _piecewise(ts, _segments(rng, T, (2, 5), samp))
        # ---------------- OOD families ----------------
        elif f == "figure8":
            vel = rng.uniform(1.0, 1.6)
            delta = rng.uniform(0.27, 0.33)
            R = WHEELBASE / np.tan(delta)
            period = 2 * np.pi * R / vel
            v = np.full_like(ts, vel)
            s = delta * np.where((ts // period) % 2 == 0, 1.0, -1.0) * rng.choice([-1, 1])
            srate = 1.5
        elif f == "zigzag":
            state = {"sg": rng.choice([-1, 1])}

            def samp():
                state["sg"] *= -1
                return (rng.uniform(1.2, 2.0), state["sg"] * rng.uniform(0.25, 0.35))

            v, s = _piecewise(ts, _segments(rng, T, (0.8, 1.6), samp))
            srate = 1.5
        elif f == "sprint":
            v, s = _piecewise(ts, _segments(rng, T, (3, 6), lambda: (rng.uniform(2.4, 3.4), rng.uniform(-0.1, 0.1))))
            acc = 2.0
        elif f == "chaos":
            v, s = _piecewise(ts, _segments(rng, T, (1, 3), lambda: (rng.uniform(0.0, 3.0), rng.uniform(-0.35, 0.35))))
            acc, srate = 2.0, 1.5
        else:
            raise ValueError(f)

        v[ts < 0.5] = 0.0  # start from rest
        self.ts = ts
        self.v = _rate_limit(v, self.dt, acc, dec)
        s = _rate_limit(np.clip(s, -STEER_MAX, STEER_MAX), self.dt, srate)
        # physical plausibility: limit lateral acceleration v^2 tan(delta) / L <= A_LAT
        s_max = np.arctan(A_LAT * WHEELBASE / np.maximum(self.v, 1e-3) ** 2)
        self.s = np.clip(s, -s_max, s_max)

    def __call__(self, t: float):
        i = min(int(t / self.dt), len(self.ts) - 1)
        return float(self.v[i]), float(self.s[i])


def make_split(families, n_per_family: int, seed0: int, duration: float = 30.0):
    return [Scenario(f, seed0 + i, duration) for f in families for i in range(n_per_family)]
