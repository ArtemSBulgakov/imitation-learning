"""Closed-loop rollouts (expert, learner, or DAgger mixture), parallelised over processes."""

from __future__ import annotations

import multiprocessing as mp
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from imitation_learning.control.expert import Expert, ExpertGains
from imitation_learning.learning.features import HistoryBuffer, ObsConfig, corrupt
from imitation_learning.learning.policies import load_policy
from imitation_learning.sim.env import ACT_DIM, EnvConfig, FollowEnv
from imitation_learning.sim.scenarios import Scenario

INFO_KEYS = ("seen", "dist_h", "alt", "center_err", "pos_err", "car_speed", "drone_speed", "tilt")


@dataclass
class RolloutSpec:
    scenario: Scenario
    beta: float = 0.0  # probability of executing the expert action (1.0 = pure expert)
    latency: int = 0  # action delay in control steps (50 ms each)
    obs: ObsConfig = field(default_factory=ObsConfig)
    seed: int = 0
    keep_images: bool = False
    expert_noise: float = 0.0  # DART-style noise injected into *executed* expert actions (labels stay clean)
    noise_rho: float = 0.9  # AR(1) correlation of the injected noise per 50 ms step
    noise_on_policy: bool = False  # also perturb the learner's actions (DAgger + noise injection)
    wind_std: float = 0.0  # wind-gust force std on the drone [N]


def run_episode(env: FollowEnv, expert: Expert, spec: RolloutSpec, policy=None, callback=None) -> dict:
    rng = np.random.default_rng(spec.seed + 1_000_003 * spec.scenario.seed)
    env.wind_std = spec.wind_std
    obs = env.reset(spec.scenario)
    if hasattr(policy, "reset"):
        policy.reset()
    hist = HistoryBuffer(spec.obs)
    queue = deque([np.zeros(ACT_DIM, np.float32)] * spec.latency)
    prev = np.zeros(ACT_DIM, np.float32)
    eta = np.zeros(ACT_DIM)
    raws, exp_a, exec_a, from_expert, infos, traj, images = [], [], [], [], [], [], []
    while True:
        s = env.privileged()
        a_exp = expert(s)
        det, pro = corrupt(obs["det"], obs["proprio"], spec.obs, rng)
        raw = np.concatenate([det, pro, prev]).astype(np.float32)
        x = hist.push(raw)
        use_exp = policy is None or rng.random() < spec.beta
        a = a_exp if use_exp else policy(x)
        if spec.expert_noise > 0 and (use_exp or spec.noise_on_policy):
            eta = spec.noise_rho * eta + np.sqrt(1 - spec.noise_rho**2) * rng.normal(0, spec.expert_noise, ACT_DIM)
            a = np.clip(a + eta, -1, 1)
        a = np.asarray(a, np.float32)
        raws.append(raw)
        exp_a.append(a_exp)
        exec_a.append(a)
        from_expert.append(use_exp)
        traj.append(np.r_[s["p"], s["yaw"], s["car_p"], s["car_yaw"], s["car_heading"]])
        if spec.keep_images:
            images.append(obs["image"])
        queue.append(a)
        obs, info = env.step(queue.popleft())
        prev = a
        infos.append([info[k] for k in INFO_KEYS])
        if callback is not None:
            callback(env, obs, info, a, a_exp, use_exp)
        if env.done:
            break
    out = dict(
        family=spec.scenario.family,
        seed=spec.scenario.seed,
        duration=spec.scenario.duration,
        follow_dist=env.cfg.follow_dist,
        follow_height=env.cfg.follow_height,
        success=env.fail_reason == "",
        fail_reason=env.fail_reason,
        t_end=env.t,
        raw=np.asarray(raws, np.float32),
        expert=np.asarray(exp_a, np.float32),
        action=np.asarray(exec_a, np.float32),
        from_expert=np.asarray(from_expert, bool),
        info=np.asarray(infos, np.float32),
        traj=np.asarray(traj, np.float32),
    )
    if spec.keep_images:
        out["images"] = np.asarray(images)
    return out


# --------------------------------------------------------------------------- parallel execution
_W: dict = {}


def _init_worker(env_cfg: EnvConfig, gains: ExpertGains | None):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _W["env"] = FollowEnv(env_cfg)
    _W["expert"] = Expert(env_cfg, gains)


def _run_chunk(args):
    policy_state, specs = args
    policy = load_policy(policy_state) if policy_state is not None else None
    return [run_episode(_W["env"], _W["expert"], sp, policy) for sp in specs]


class Runner:
    """Persistent process pool; each worker owns a MuJoCo model, renderer and expert."""

    def __init__(self, env_cfg: EnvConfig | None = None, n_workers: int | None = None, gains=None):
        self.env_cfg = env_cfg or EnvConfig()
        self.n = n_workers or int(os.environ.get("IL_WORKERS", 0)) or max(1, (os.cpu_count() or 4) - 1)
        ctx = mp.get_context("spawn")
        self.pool = ProcessPoolExecutor(self.n, mp_context=ctx, initializer=_init_worker, initargs=(self.env_cfg, gains))

    def run(self, specs: list[RolloutSpec], policy_state: dict | None = None, chunk: int | None = None) -> list[dict]:
        if not specs:
            return []
        chunk = chunk or max(1, int(np.ceil(len(specs) / (2 * self.n))))
        chunks = [(policy_state, specs[i : i + chunk]) for i in range(0, len(specs), chunk)]
        out = []
        for res in self.pool.map(_run_chunk, chunks):
            out.extend(res)
        return out

    def close(self):
        self.pool.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def specs_for(scenarios, obs: ObsConfig, beta=0.0, latency=0, seed=0, keep_images=False, expert_noise=0.0, noise_on_policy=False, wind_std=0.0):
    return [
        RolloutSpec(sc, beta, latency, obs, seed, keep_images, expert_noise, noise_on_policy=noise_on_policy, wind_std=wind_std)
        for sc in scenarios
    ]


# --------------------------------------------------------------------------- metrics
def episode_metrics(ep: dict) -> dict:
    """Per-episode metrics; target distance/height are read from the episode (EnvConfig)."""
    follow_dist = ep.get("follow_dist", EnvConfig.follow_dist)
    follow_height = ep.get("follow_height", EnvConfig.follow_height)
    I = ep["info"]
    seen, dist_h, alt, cerr, perr = I[:, 0], I[:, 1], I[:, 2], I[:, 3], I[:, 4]
    a = ep["action"]
    return dict(
        family=ep["family"],
        seed=ep["seed"],
        success=float(ep["success"]),
        fail_reason=ep["fail_reason"] or "ok",
        survival=float(ep["t_end"] / ep["duration"]),
        visibility=float(seen.mean()),
        pos_err=float(perr.mean()),
        dist_err=float(np.abs(dist_h - follow_dist).mean()),
        alt_err=float(np.abs(alt - follow_height).mean()),
        center_err=float(np.nanmean(cerr)) if np.isfinite(cerr).any() else np.nan,
        jerk=float(np.abs(np.diff(a, axis=0)).mean()) if len(a) > 1 else np.nan,
        action_mse=float(((ep["action"] - ep["expert"]) ** 2).mean()),
        steps=len(a),
    )


def save_episodes(path, episodes: list[dict]):
    """Concatenate episodes into one compressed npz with boundaries + metadata."""
    lens = np.array([len(e["raw"]) for e in episodes])
    np.savez_compressed(
        path,
        raw=np.concatenate([e["raw"] for e in episodes]),
        expert=np.concatenate([e["expert"] for e in episodes]),
        action=np.concatenate([e["action"] for e in episodes]),
        from_expert=np.concatenate([e["from_expert"] for e in episodes]),
        info=np.concatenate([e["info"] for e in episodes]),
        traj=np.concatenate([e["traj"] for e in episodes]),
        lens=lens,
        family=np.array([e["family"] for e in episodes]),
        seed=np.array([e["seed"] for e in episodes]),
        success=np.array([e["success"] for e in episodes]),
        fail_reason=np.array([e["fail_reason"] for e in episodes]),
        t_end=np.array([e["t_end"] for e in episodes]),
        duration=np.array([e["duration"] for e in episodes]),
    )


def load_episodes(path) -> list[dict]:
    z = np.load(path, allow_pickle=False)
    bounds = np.r_[0, np.cumsum(z["lens"])]
    eps = []
    for i in range(len(z["lens"])):
        s = slice(bounds[i], bounds[i + 1])
        eps.append(
            dict(
                raw=z["raw"][s],
                expert=z["expert"][s],
                action=z["action"][s],
                from_expert=z["from_expert"][s],
                info=z["info"][s],
                traj=z["traj"][s],
                family=str(z["family"][i]),
                seed=int(z["seed"][i]),
                success=bool(z["success"][i]),
                fail_reason=str(z["fail_reason"][i]),
                t_end=float(z["t_end"][i]),
                duration=float(z["duration"][i]),
            )
        )
    return eps

