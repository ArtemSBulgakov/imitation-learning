"""Supervised training of imitation policies + the DAgger loop."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from imitation_learning.learning.features import ObsConfig, stack_history
from imitation_learning.learning.policies import make_policy
from imitation_learning.rollout import Runner, episode_metrics, specs_for
from imitation_learning.sim.scenarios import TRAIN_FAMILIES, Scenario


def chunk_labels(expert: np.ndarray, H: int) -> np.ndarray:
    """(T, 4) expert actions -> (T, 4H): actions t..t+H-1 of the same episode (last one repeated)."""
    T = len(expert)
    idx = np.minimum(np.arange(T)[:, None] + np.arange(H)[None, :], T - 1)
    return expert[idx].reshape(T, -1)


def build_xy(episodes: list[dict], obs: ObsConfig, chunk: int = 1):
    X = np.concatenate([stack_history(e["raw"], obs) for e in episodes])
    Y = np.concatenate([chunk_labels(e["expert"], chunk) if chunk > 1 else e["expert"] for e in episodes])
    return X, Y


def augment_dropout(episodes: list[dict], p: float, seed: int = 0, copies: int = 1) -> list[dict]:
    """Detection-dropout augmentation: copies of the episodes in which each frame's detection is
    zeroed with probability p. Labels are unchanged (the expert acts on the true state), so this
    needs no extra expert queries."""
    rng = np.random.default_rng(seed)
    out = list(episodes)
    for _ in range(copies):
        for e in episodes:
            r = e["raw"].copy()
            r[rng.random(len(r)) < p, :6] = 0.0
            out.append({**e, "raw": r})
    return out


def n_labels(episodes) -> int:
    return int(sum(len(e["raw"]) for e in episodes))


def train_policy(kind: str, episodes, obs: ObsConfig, seed: int = 0, val_episodes=None, verbose=False, chunk: int = 1, aug_dropout: float = 0.0, **kw):
    n_lab = n_labels(episodes)
    if aug_dropout > 0:
        episodes = augment_dropout(episodes, aug_dropout, seed)
    if chunk > 1:
        from imitation_learning.learning.policies import ChunkedPolicy, MLPPolicy

        X, Y = build_xy(episodes, obs, chunk)
        base = MLPPolicy(seed=seed, **kw)
        hist = base.fit(X, Y)
        pol = ChunkedPolicy(base, chunk)
        hist["n_labels"] = n_lab
        hist["train_mse"] = float(((pol.predict(X[:20000]) - Y[:20000, :4]) ** 2).mean())
        return pol, hist
    X, Y = build_xy(episodes, obs)
    Xv = Yv = None
    if val_episodes:
        Xv, Yv = build_xy(val_episodes, obs)
    pol = make_policy(kind, seed=seed, **kw)
    t0 = time.time()
    hist = pol.fit(X, Y, Xval=Xv, Yval=Yv, verbose=verbose) if kind == "mlp" else pol.fit(X, Y)
    hist = hist or {}
    hist["fit_time"] = time.time() - t0
    hist["n_labels"] = n_lab
    if Xv is not None:
        hist["val_mse"] = float(((pol.predict(Xv) - Yv) ** 2).mean())
    hist["train_mse"] = float(((pol.predict(X[:20000]) - Y[:20000]) ** 2).mean())
    return pol, hist


def offline_mse(pol, episodes, obs: ObsConfig) -> float:
    X, Y = build_xy(episodes, obs)
    return float(((np.clip(pol.predict(X), -1, 1) - Y) ** 2).mean())


@dataclass
class DaggerConfig:
    iters: int = 8
    episodes_per_iter: int = 10
    beta0: float = 0.5  # beta_i = beta0 * decay^(i-1); beta = P(execute expert action)
    beta_decay: float = 0.5
    duration: float = 30.0
    scenario_seed0: int = 20_000  # disjoint from demo / test seeds
    noise: float = 0.0  # optional DART-style noise injected into executed actions during DAgger rollouts


def dagger_scenarios(cfg: DaggerConfig, it: int, run_seed: int):
    out = []
    for k in range(cfg.episodes_per_iter):
        fam = TRAIN_FAMILIES[(k + it) % len(TRAIN_FAMILIES)]
        out.append(Scenario(fam, cfg.scenario_seed0 + 1000 * run_seed + 50 * it + k, cfg.duration))
    return out


def run_dagger(
    runner: Runner,
    init_episodes: list[dict],
    cfg: DaggerConfig,
    obs: ObsConfig,
    kind: str = "mlp",
    seed: int = 0,
    eval_fn=None,
    log=print,
    **policy_kw,
):  # policy_kw may contain chunk=..., aug_dropout=...
    """Ross et al. (2011) DAgger with a beta-mixture and full data aggregation.

    iteration 0 = behaviour cloning on init_episodes. Each further iteration rolls
    out the current mixture policy, labels *every visited state* with the expert,
    aggregates and retrains from scratch.
    """
    data = list(init_episodes)
    history = []
    pol, h = train_policy(kind, data, obs, seed=seed, **policy_kw)
    for it in range(cfg.iters + 1):
        rec = dict(iter=it, n_labels=n_labels(data), n_episodes=len(data), train_mse=h.get("train_mse"))
        if eval_fn is not None:
            rec.update(eval_fn(pol))
        rec["policy"] = pol.state()
        history.append(rec)
        log(
            f"[dagger seed={seed}] iter {it} labels={rec['n_labels']} "
            + " ".join(f"{k}={v:.3f}" for k, v in rec.items() if isinstance(v, float) and k != "train_mse")
        )
        if it == cfg.iters:
            break
        beta = cfg.beta0 * cfg.beta_decay**it
        specs = specs_for(
            dagger_scenarios(cfg, it, seed), obs, beta=beta, seed=seed * 100 + it, expert_noise=cfg.noise, noise_on_policy=cfg.noise > 0
        )
        new = runner.run(specs, pol.state())
        succ = np.mean([e["success"] for e in new])
        log(f"    collected {n_labels(new)} labels (beta={beta:.3f}, rollout success={succ:.2f})")
        data += new
        pol, h = train_policy(kind, data, obs, seed=seed, **policy_kw)
    return pol, history


def evaluate(runner: Runner, policy_state, scenarios, obs: ObsConfig, latency=0, seed=0, beta=0.0):
    eps = runner.run(specs_for(scenarios, obs, beta=beta, latency=latency, seed=seed), policy_state)
    return [episode_metrics(e) for e in eps], eps


def summarize(metrics: list[dict]) -> dict:
    keys = ["success", "survival", "visibility", "pos_err", "dist_err", "center_err", "jerk", "action_mse"]
    return {k: float(np.nanmean([m[k] for m in metrics])) for k in keys}

