"""Validate the recorded demonstrations.

    uv run python -m imitation_learning.scripts.check_data

Checks
  * shapes, finiteness, action ranges / saturation, detection validity, episode lengths
  * determinism: re-simulating recorded episodes reproduces observations and labels exactly
  * open-loop replay: re-applying the recorded *executed* actions reproduces the trajectory
    (the stored actions are exactly what drove the simulator)
  * label consistency: the policy input built offline (stack_history) equals the input built
    online (HistoryBuffer) for the same episode
  * plots: action / feature distributions, top-down trajectories, train-vs-test feature coverage
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imitation_learning.control.expert import Expert
from imitation_learning.learning.features import HistoryBuffer, ObsConfig, stack_history
from imitation_learning.paths import CHECKS, DATA
from imitation_learning.rollout import RolloutSpec, load_episodes, run_episode
from imitation_learning.sim.env import EnvConfig, FollowEnv
from imitation_learning.sim.scenarios import Scenario
from imitation_learning.viz.style import apply_style

apply_style()
DET_NAMES = ["u", "v", "size", "bbox w", "bbox h", "valid"]
PRO_NAMES = ["v_fwd", "v_left", "v_up", "gyro x", "gyro y", "gyro z", "g_x", "g_y", "altitude"]
ACT_NAMES = ["v_x cmd", "v_y cmd", "v_z cmd", "yaw-rate cmd"]


def main():
    rep = {}
    eps = load_episodes(DATA / "demos_train.npz")
    dart = load_episodes(DATA / "demos_dart.npz")
    raw = np.concatenate([e["raw"] for e in eps])
    Y = np.concatenate([e["expert"] for e in eps])
    lens = np.array([len(e["raw"]) for e in eps])
    rep["n_episodes"] = len(eps)
    rep["n_samples"] = int(len(raw))
    rep["episode_len"] = dict(min=int(lens.min()), max=int(lens.max()), mean=float(lens.mean()))
    rep["finite"] = bool(np.isfinite(raw).all() and np.isfinite(Y).all())
    rep["raw_dim"] = raw.shape[1]
    rep["detection_valid_ratio"] = float(raw[:, 5].mean())
    rep["action_abs_max"] = np.abs(Y).max(0).round(3).tolist()
    rep["action_saturated_frac"] = (np.abs(Y) >= 0.999).mean(0).round(4).tolist()
    rep["executed_equals_label (pure expert)"] = bool(np.allclose(np.concatenate([e["action"] for e in eps]), Y))
    rep["families"] = {f: int(sum(e["family"] == f for e in eps)) for f in sorted({e["family"] for e in eps})}
    Yd = np.concatenate([e["expert"] for e in dart])
    Ad = np.concatenate([e["action"] for e in dart])
    rep["dart_executed_minus_label_std"] = (Ad - Yd).std(0).round(4).tolist()

    # ---- determinism + open-loop replay on a few episodes
    env = FollowEnv(EnvConfig())
    ex = Expert(env.cfg)
    det_err, replay_err = [], []
    for e in eps[:: len(eps) // 5][:5]:
        sc = Scenario(e["family"], e["seed"], e["duration"])
        e2 = run_episode(env, ex, RolloutSpec(sc, beta=1.0))
        det_err.append(max(np.abs(e2["raw"] - e["raw"]).max(), np.abs(e2["expert"] - e["expert"]).max()))
        env.reset(sc)
        traj = []
        for a in e["action"]:
            s = env.privileged()
            traj.append(np.r_[s["p"], s["yaw"], s["car_p"], s["car_yaw"], s["car_heading"]])
            env.step(a)
        replay_err.append(float(np.abs(np.asarray(traj) - e["traj"]).max()))
    rep["determinism_max_abs_diff"] = float(max(det_err))
    rep["open_loop_replay_max_traj_diff"] = float(max(replay_err))

    # ---- offline vs online history stacking
    obs = ObsConfig(history=4, stride=2)
    Xoff = stack_history(eps[0]["raw"], obs)
    hb = HistoryBuffer(obs)
    Xon = np.stack([hb.push(r) for r in eps[0]["raw"]])
    rep["history_offline_equals_online"] = bool(np.allclose(Xoff, Xon))

    with open(CHECKS / "data_checks.json", "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))

    # ---- plots
    fig, ax = plt.subplots(2, 4, figsize=(14, 6))
    for i in range(4):
        ax[0, i].hist(Y[:, i], 80, color="#2a9d8f", alpha=0.85, label="expert labels")
        ax[0, i].hist(Ad[:, i], 80, color="#f4a261", alpha=0.45, label="DART executed")
        ax[0, i].set_title(ACT_NAMES[i] + " (normalised)")
    ax[0, 0].legend(fontsize=8)
    for j, (k, name) in enumerate([(0, "u"), (1, "v"), (2, "size"), (14, "altitude")]):
        ax[1, j].hist(raw[:, k], 80, color="#457b9d", alpha=0.85)
        ax[1, j].set_title(f"observation: {name}")
    fig.suptitle(f"Demonstration dataset: {len(eps)} episodes, {len(raw)} (observation, action) pairs")
    fig.tight_layout()
    fig.savefig(CHECKS / "dataset_distributions.png", dpi=140)
    plt.close(fig)

    fig, axs = plt.subplots(2, 5, figsize=(17, 7))
    fams = list(rep["families"])
    for col, fam in enumerate(fams):
        sel = [e for e in eps if e["family"] == fam][:2]
        for row, e in enumerate(sel):
            a = axs[row, col]
            T = e["traj"]
            a.plot(T[:, 4], T[:, 5], color="#e63946", lw=2, label="car")
            a.plot(T[:, 0], T[:, 1], color="#1d3557", lw=1.2, label="drone")
            for k in range(0, len(T), 60):
                a.plot([T[k, 0], T[k, 4]], [T[k, 1], T[k, 5]], color="#999", lw=0.6)
            a.set_aspect("equal")
            a.set_title(f"{fam} #{e['seed']}")
            if row == 0 and col == 0:
                a.legend(fontsize=8)
    fig.suptitle("Expert demonstrations: top-down trajectories (grey: drone-car line every 3 s)")
    fig.tight_layout()
    fig.savefig(CHECKS / "demo_trajectories.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
