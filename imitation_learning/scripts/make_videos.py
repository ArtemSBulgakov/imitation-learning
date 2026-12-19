"""Demo videos + failure-case figures from the trained seed-0 policies.

    uv run python -m imitation_learning.scripts.make_videos

Picks (from the cached E1 evaluation) an in-distribution scenario where BC fails while
DART/DAgger succeed, and an OOD scenario where DAgger fails while DART succeeds, then
re-simulates them (deterministically) with video recording.
"""

from __future__ import annotations

import json
import pickle

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imitation_learning.control.expert import Expert
from imitation_learning.learning.features import ObsConfig
from imitation_learning.learning.policies import load_policy
from imitation_learning.paths import EXPS, FIGS, MODELS, VIDEOS
from imitation_learning.rollout import RolloutSpec, run_episode
from imitation_learning.sim.env import EnvConfig, FollowEnv
from imitation_learning.sim.scenarios import Scenario
from imitation_learning.viz.style import apply_style
from imitation_learning.viz.video import VideoRecorder

apply_style()
OBS = ObsConfig(history=4, stride=2)
COL = {"Expert": "#2b2d42", "BC": "#e63946", "BC+DART": "#f4a261", "DAgger": "#2a9d8f"}
FILE = {"BC": "mlp_bc", "BC+DART": "mlp_dart", "DAgger": "mlp_dagger"}


def load_pol(name, seed=0):
    with open(MODELS / f"main__{FILE[name]}_s{seed}.pkl", "rb") as f:
        return load_policy(pickle.load(f))


def episodes_of(name, seed=0):
    return json.loads((EXPS / "main" / f"{FILE[name]}_s{seed}.json").read_text())["episodes"]


def record(name, sc, policy, scale=1.0, title=None):
    env = FollowEnv(EnvConfig())
    rec = VideoRecorder(env, 1280, 720, title or name)
    spec = RolloutSpec(sc, beta=1.0 if policy is None else 0.0, obs=OBS)
    frames = []

    def cb(*a):
        rec(*a)
        f = rec.frames.pop()
        if scale != 1.0:
            f = cv2.resize(f, (int(1280 * scale), int(720 * scale)), interpolation=cv2.INTER_AREA)
        frames.append(f)

    ep = run_episode(env, Expert(env.cfg), spec, policy, callback=cb)
    return ep, frames


def write(path, frames, fps=20, hold=25):
    frames = frames + [frames[-1]] * hold
    imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=7, macro_block_size=8)
    print("wrote", path, len(frames))


def tile(frame_lists, cols):
    n = max(len(f) for f in frame_lists)
    out = []
    for i in range(n):
        tiles = [f[min(i, len(f) - 1)] for f in frame_lists]
        rows = [np.concatenate(tiles[r * cols : (r + 1) * cols], axis=1) for r in range(len(tiles) // cols)]
        out.append(np.concatenate(rows, axis=0))
    return out


def pick(cond_fail, cond_ok, fams):
    fail = {(e["family"], e["seed"]): e for e in episodes_of(cond_fail)}
    best = None
    for (fam, seed), e in fail.items():
        if fam not in fams or e["success"]:
            continue
        oks = all(next(x for x in episodes_of(m) if x["family"] == fam and x["seed"] == seed)["success"] for m in cond_ok)
        if oks and (best is None or abs(e["survival"] - 0.35) < abs(best[2] - 0.35)):
            best = (fam, seed, e["survival"])
    return best


def topdown(ax, ep, color, label, car=True):
    T = ep["traj"]
    if car:
        ax.plot(T[:, 4], T[:, 5], color="#555", lw=3, alpha=0.5, label="car")
        ax.plot(T[0, 4], T[0, 5], "o", color="#555")
    ax.plot(T[:, 0], T[:, 1], color=color, lw=1.6, label=label)
    if not ep["success"]:
        ax.plot(T[-1, 0], T[-1, 1], "X", color=color, ms=12, mec="k")


def main():
    from imitation_learning.sim.scenarios import OOD_FAMILIES, TRAIN_FAMILIES

    pols = {m: load_pol(m) for m in FILE}
    # ---------------------------------------------------------------- 1. expert showcase
    ep, fr = record("Expert", Scenario("slalom", 5003), None, title="Expert (privileged state)")
    write(VIDEOS / "01_expert_slalom.mp4", fr)

    # ---------------------------------------------------------------- 2. ID scenario: BC fails
    fam, seed, surv = pick("BC", ["BC+DART", "DAgger"], TRAIN_FAMILIES)
    sc = Scenario(fam, seed)
    print("ID showcase:", sc, "BC survival", surv)
    eps, grids = {}, []
    for name, pol in [("Expert", None), ("BC", pols["BC"]), ("BC+DART", pols["BC+DART"]), ("DAgger", pols["DAgger"])]:
        title = {"Expert": "Expert (privileged)", "BC": "Behaviour Cloning", "BC+DART": "BC + DART noise", "DAgger": "DAgger"}[name]
        ep, fr = record(name, sc, pol, scale=0.5, title=title)
        eps[name] = ep
        grids.append(fr)
        if name in ("BC", "DAgger"):
            big = [cv2.resize(f, (1280, 720), interpolation=cv2.INTER_LINEAR) for f in fr]
            write(VIDEOS / f"02_{name.lower()}_{fam}.mp4", big)
    write(VIDEOS / "03_comparison_grid_id.mp4", tile(grids, 2))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    first = True
    for name in ("Expert", "BC", "BC+DART", "DAgger"):
        topdown(ax, eps[name], COL[name], name + ("" if eps[name]["success"] else " (fail)"), car=first)
        first = False
    ax.set_aspect("equal")
    ax.legend(fontsize=9)
    ax.set_title(f"Same scenario ({fam} #{seed}): top-down paths")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax = axes[1]
    dt = 0.05
    e = eps["BC"]
    t = np.arange(len(e["info"])) * dt
    lost = e["info"][:, 0] < 0.5
    for i in np.where(lost)[0]:
        ax.axvspan(t[i] - dt / 2, t[i] + dt / 2, color="#ffccd5", lw=0)
    dev = np.abs(e["action"] - e["expert"]).max(1)
    ax.plot(t, e["info"][:, 2], color=COL["BC"], lw=2.2, label="BC altitude [m]")
    ax.plot(t, e["info"][:, 1], color="#6c757d", lw=1.6, label="BC distance to car [m]")
    ax.plot(t, dev, color="#264653", lw=1, label="max |a_BC − a_expert| (normalised)")
    ax.plot(t, e["action"][:, 2] * EnvConfig().v_z_max, color=COL["BC"], lw=1, ls="--", label="BC $v_z$ command [m/s]")
    e2 = eps["DAgger"]
    ax.plot(np.arange(len(e2["info"])) * dt, e2["info"][:, 2], color=COL["DAgger"], lw=1.6, label="DAgger altitude [m]")
    i_dev = int(np.argmax(dev > 0.15))
    ax.axvline(t[i_dev], color="#264653", ls=":", lw=1)
    ax.text(t[i_dev] + 0.2, 4.6, "first large\ndeviation", fontsize=8)
    if lost.any():
        ax.text(t[np.argmax(lost)] + 0.1, 3.6, "target\nlost", fontsize=8, color="#c9184a")
    ax.set_xlim(0, min(30, t[-1] + 6))
    ax.set_ylim(-1.7, 5.3)
    ax.set_xlabel("time [s]")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.set_title("BC failure chain: deviation → target lost → extrapolated command → crash")
    fig.tight_layout()
    fig.savefig(FIGS / "e6_failure_id.png", dpi=170)
    plt.close(fig)

    stats = {n: dict(success=bool(eps[n]["success"]), t_end=float(eps[n]["t_end"])) for n in eps}

    # ---------------------------------------------------------------- failure chain over the full test set
    from imitation_learning.rollout import Runner, specs_for
    from imitation_learning.scripts.collect_demos import test_splits

    tid, tood = test_splits()
    chain = {}
    with Runner() as R:
        for name in ("BC", "BC+DART", "DAgger"):
            res = R.run(specs_for(tid + tood, OBS), pols[name].state())
            fails = [x for x in res if not x["success"]]
            pre, lag, dev_t, sat = 0, [], [], []
            for x in fails:
                seen = x["info"][:, 0]
                if (seen < 0.5).any():
                    pre += 1
                    lag.append((len(seen) - np.argmax(seen < 0.5)) * 0.05)
                d = np.abs(x["action"] - x["expert"]).max(1)
                dev_t.append(float(np.argmax(d > 0.15) * 0.05))
                sat.append(float((np.abs(x["action"]) > 0.99).any()))
            chain[name] = dict(
                n_test=len(res),
                n_fail=len(fails),
                fail_reasons={r: sum(x["fail_reason"] == r for x in fails) for r in {x["fail_reason"] for x in fails}},
                fails_preceded_by_target_loss=pre,
                median_s_from_first_loss_to_failure=float(np.median(lag)) if lag else None,
                median_time_first_large_deviation_s=float(np.median(dev_t)) if dev_t else None,
                frac_fails_with_saturated_command=float(np.mean(sat)) if sat else None,
            )
    from imitation_learning.paths import DATA
    from imitation_learning.rollout import load_episodes

    for nm, path in (("expert demos", "demos_train.npz"), ("DART demos", "demos_dart.npz")):
        d = load_episodes(DATA / path)
        chain[f"{nm}: fraction of frames without detection"] = float(np.mean(np.concatenate([x["raw"][:, 5] for x in d]) < 0.5))
    print(json.dumps(chain, indent=1))
    (VIDEOS / "failure_chain.json").write_text(json.dumps(chain, indent=1))

    # ---------------------------------------------------------------- 3. OOD: DAgger fails, DART succeeds
    best = pick("DAgger", ["BC+DART"], OOD_FAMILIES)
    if best:
        fam2, seed2, _ = best
        sc2 = Scenario(fam2, seed2)
        print("OOD showcase:", sc2)
        e_dag, f_dag = record("DAgger", sc2, pols["DAgger"], scale=0.5, title="DAgger (OOD target)")
        e_dart, f_dart = record("BC+DART", sc2, pols["BC+DART"], scale=0.5, title="BC + DART (OOD target)")
        write(VIDEOS / "04_ood_dagger_vs_dart.mp4", tile([f_dag, f_dart], 2))
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        topdown(ax, e_dart, COL["BC+DART"], "BC+DART")
        topdown(ax, e_dag, COL["DAgger"], "DAgger" + ("" if e_dag["success"] else " (fail)"), car=False)
        ax.set_aspect("equal")
        ax.legend(fontsize=9)
        ax.set_title(f"OOD scenario ({fam2} #{seed2})")
        fig.tight_layout()
        fig.savefig(FIGS / "e6_failure_ood.png", dpi=170)
        plt.close(fig)

    # ---------------------------------------------------------------- 4. OOD showcase for DART (figure-8)
    ep, fr = record("BC+DART", Scenario("figure8", 5001), pols["BC+DART"], title="BC + DART on unseen figure-8")
    write(VIDEOS / "05_dart_figure8_ood.mp4", fr)
    (VIDEOS / "showcase.json").write_text(json.dumps(dict(id=[fam, seed], ood=list(best[:2]) if best else None, id_runs=stats), indent=1))


if __name__ == "__main__":
    main()
