"""All experiments of the report (resumable: every run is cached as JSON).

    uv run python -m imitation_learning.scripts.experiments main      # A: policy class x data strategy, 3 seeds
    uv run python -m imitation_learning.scripts.experiments budget    # B: success vs. expert-label budget
    uv run python -m imitation_learning.scripts.experiments ablation  # C: observation design / causal confusion
    uv run python -m imitation_learning.scripts.experiments robust    # D: noise, dropout, latency
    uv run python -m imitation_learning.scripts.experiments all

Results: results/experiments/<exp>/<run>.json, policies: results/models/<run>.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import asdict, replace

import numpy as np

from imitation_learning.learning.features import ObsConfig
from imitation_learning.learning.train import DaggerConfig, offline_mse, run_dagger, summarize, train_policy
from imitation_learning.paths import DATA, EXPS, MODELS
from imitation_learning.rollout import Runner, episode_metrics, load_episodes, specs_for
from imitation_learning.scripts.collect_demos import test_splits
from imitation_learning.sim.scenarios import OOD_FAMILIES, TRAIN_FAMILIES

SEEDS = (0, 1, 2)
MLP_SEEDS = (0, 1, 2, 3, 4)  # MLP policies are seed-sensitive under BC -> 5 seeds for the main table
OBS = ObsConfig(history=4, stride=2)
DCFG = DaggerConfig(iters=8, episodes_per_iter=10)
INIT_EPS = 20  # DAgger starts from BC on 20 demos (12k labels); +10 episodes (~6k labels) per iteration
MAIN_BUDGET_EPS = 100  # BC / DART: 100 demos = 60k labels  ==  DAgger after 8 iterations


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Ctx:
    def __init__(self):
        self.R = Runner()
        self.demos = load_episodes(DATA / "demos_train.npz")
        self.dart = load_episodes(DATA / "demos_dart.npz")
        self.val = load_episodes(DATA / "demos_val.npz")
        self.test_id, self.test_ood = test_splits()

    def subset(self, pool, n_eps, seed):
        """Family-balanced subset of n_eps episodes (seed-dependent)."""
        rng = np.random.default_rng(seed)
        per = n_eps // len(TRAIN_FAMILIES)
        out = []
        for f in TRAIN_FAMILIES:
            idx = [i for i, e in enumerate(pool) if e["family"] == f]
            out += [pool[i] for i in rng.permutation(idx)[:per]]
        return out

    def eval(self, policy_state, obs=OBS, latency=0, ood=True, seed=0, scen=None, wind=0.0):
        scen = scen if scen is not None else self.test_id + (self.test_ood if ood else [])
        eps = self.R.run(specs_for(scen, obs, latency=latency, seed=seed, wind_std=wind), policy_state)
        return [episode_metrics(e) for e in eps]


def split_summary(ms):
    out = {}
    for name, fams in (("id", TRAIN_FAMILIES), ("ood", OOD_FAMILIES)):
        sel = [m for m in ms if m["family"] in fams]
        if sel:
            out.update({f"{name}_{k}": v for k, v in summarize(sel).items()})
    return out


def cached(exp, name):
    p = EXPS / exp / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def store(exp, name, rec, policy=None):
    d = EXPS / exp
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(rec, indent=1, default=float))
    if policy is not None:
        with open(MODELS / f"{exp}__{name}.pkl", "wb") as f:
            pickle.dump(policy, f)


def train_bc_like(ctx, kind, strategy, n_eps, seed, obs=OBS, **kw):  # kw: chunk, aug_dropout, ...
    pool = ctx.dart if strategy == "dart" else ctx.demos
    eps = ctx.subset(pool, n_eps, seed)
    return train_policy(kind, eps, obs, seed=seed, **kw)


def run_dagger_rec(ctx, kind, seed, obs=OBS, init_eps=INIT_EPS, dcfg=DCFG, curve=False, **kw):
    init = ctx.subset(ctx.demos, init_eps, seed)
    eval_fn = None
    if curve:

        def eval_fn(pol):
            return split_summary(ctx.eval(pol.state(), obs))

    pol, hist = run_dagger(ctx.R, init, dcfg, obs, kind, seed=seed, eval_fn=eval_fn, log=log, **kw)
    curve_rec = [{k: v for k, v in h.items() if k != "policy"} for h in hist]
    return pol, curve_rec


# ============================================================================ A: main comparison
def exp_main(ctx):
    for seed in MLP_SEEDS:
        for kind in ("mlp", "linear", "knn"):
            if kind != "mlp" and seed not in SEEDS:
                continue
            for strat in ("bc", "dart", "dagger"):
                name = f"{kind}_{strat}_s{seed}"
                if cached("main", name):
                    continue
                t0 = time.time()
                if strat == "dagger":
                    pol, curve = run_dagger_rec(ctx, kind, seed, curve=(kind == "mlp"))
                    n_lab = curve[-1]["n_labels"]
                else:
                    pol, h = train_bc_like(ctx, kind, strat, MAIN_BUDGET_EPS, seed)
                    curve, n_lab = None, h["n_labels"]
                ms = ctx.eval(pol.state())
                rec = dict(
                    kind=kind,
                    strategy=strat,
                    seed=seed,
                    n_labels=n_lab,
                    val_mse=offline_mse(pol, ctx.val, OBS),
                    summary=split_summary(ms),
                    episodes=ms,
                    curve=curve,
                    wall=time.time() - t0,
                )
                store("main", name, rec, pol.state())
                s = rec["summary"]
                log(f"[main] {name}: labels={n_lab} val_mse={rec['val_mse']:.4f} ID succ={s['id_success']:.2f} OOD succ={s['ood_success']:.2f}")
    # expert reference on the same test scenarios
    if not cached("main", "expert"):
        eps = ctx.R.run(specs_for(ctx.test_id + ctx.test_ood, OBS, beta=1.0))
        ms = [episode_metrics(e) for e in eps]
        store("main", "expert", dict(kind="expert", strategy="expert", seed=0, summary=split_summary(ms), episodes=ms))


# ============================================================================ B: label budget
def exp_budget(ctx):
    for seed in SEEDS:
        for strat in ("bc", "dart"):
            for n_eps in (10, 20, 50, 100, 200):
                name = f"mlp_{strat}_{n_eps}eps_s{seed}"
                if cached("budget", name):
                    continue
                if n_eps == MAIN_BUDGET_EPS and cached("main", f"mlp_{strat}_s{seed}"):
                    rec = cached("main", f"mlp_{strat}_s{seed}")
                    rec.pop("episodes", None)
                    store("budget", name, rec)
                    continue
                pol, h = train_bc_like(ctx, "mlp", strat, n_eps, seed)
                ms = ctx.eval(pol.state())
                rec = dict(strategy=strat, seed=seed, n_labels=h["n_labels"], val_mse=offline_mse(pol, ctx.val, OBS), summary=split_summary(ms))
                store("budget", name, rec)
                log(f"[budget] {name}: {rec['summary']['id_success']:.2f} / {rec['summary']['ood_success']:.2f}")


# ============================================================================ C: observation ablation
ABLATIONS = {
    "K1": ObsConfig(history=1, stride=1),
    "K4": OBS,
    "K8": ObsConfig(history=8, stride=2),
    "K4+prev_action": ObsConfig(history=4, stride=2, use_prev_action=True),
    "K4-no_velocity": ObsConfig(history=4, stride=2, drop_velocity=True),
}


def exp_ablation(ctx):
    for seed in SEEDS[:2]:
        for abl, obs in ABLATIONS.items():
            for strat in ("bc", "dagger"):
                name = f"{abl}_{strat}_s{seed}"
                if cached("ablation", name):
                    continue
                if abl == "K4" and cached("main", f"mlp_{strat}_s{seed}"):
                    rec = cached("main", f"mlp_{strat}_s{seed}")
                    rec.pop("episodes", None)
                    rec["ablation"] = abl
                    store("ablation", name, rec)
                    continue
                if strat == "dagger":
                    pol, curve = run_dagger_rec(ctx, "mlp", seed, obs=obs)
                    n_lab = curve[-1]["n_labels"]
                else:
                    pol, h = train_bc_like(ctx, "mlp", "bc", MAIN_BUDGET_EPS, seed, obs=obs)
                    n_lab = h["n_labels"]
                ms = ctx.eval(pol.state(), obs)
                rec = dict(ablation=abl, strategy=strat, seed=seed, n_labels=n_lab, val_mse=offline_mse(pol, ctx.val, obs), summary=split_summary(ms))
                store("ablation", name, rec)
                log(f"[ablation] {name}: {rec['summary']['id_success']:.2f} / {rec['summary']['ood_success']:.2f} val_mse={rec['val_mse']:.4f}")


# ============================================================================ D: robustness
ROBUST = [
    ("clean", {}, 0),
    ("pix0.02", dict(pix_noise=0.02), 0),
    ("pix0.05", dict(pix_noise=0.05), 0),
    ("pix0.10", dict(pix_noise=0.10), 0),
    ("drop0.1", dict(dropout=0.1), 0),
    ("drop0.3", dict(dropout=0.3), 0),
    ("drop0.5", dict(dropout=0.5), 0),
    ("lat50ms", {}, 1),
    ("lat100ms", {}, 2),
    ("lat200ms", {}, 4),
    ("vel0.3", dict(vel_noise=0.3), 0),
]
WIND = [("wind1N", 1.0), ("wind2N", 2.0), ("wind4N", 4.0)]


def exp_robust(ctx):
    for seed in SEEDS[:2]:
        for method in ("mlp_dart", "mlp_dagger", "mlp_bc", "expert"):
            for cond, kw, lat in ROBUST:
                name = f"{method}_{cond}_s{seed}"
                if cached("robust", name):
                    continue
                obs = replace(OBS, **kw)
                if method == "expert":
                    if seed > 0:
                        continue
                    eps = ctx.R.run(specs_for(ctx.test_id + ctx.test_ood, obs, beta=1.0, latency=lat))
                    ms = [episode_metrics(e) for e in eps]
                else:
                    with open(MODELS / f"main__{method}_s{seed}.pkl", "rb") as f:
                        st = pickle.load(f)
                    ms = ctx.eval(st, obs, latency=lat)
                rec = dict(method=method, condition=cond, seed=seed, obs=asdict(obs), latency=lat, summary=split_summary(ms))
                store("robust", name, rec)
                log(f"[robust] {name}: ID {rec['summary']['id_success']:.2f} OOD {rec['summary']['ood_success']:.2f}")
            for cond, w in WIND:
                name = f"{method}_{cond}_s{seed}"
                if cached("robust", name) or (method == "expert" and seed > 0):
                    continue
                if method == "expert":
                    eps = ctx.R.run(specs_for(ctx.test_id + ctx.test_ood, OBS, beta=1.0, wind_std=w))
                    ms = [episode_metrics(e) for e in eps]
                else:
                    with open(MODELS / f"main__{method}_s{seed}.pkl", "rb") as f:
                        st = pickle.load(f)
                    ms = ctx.eval(st, OBS, wind=w)
                rec = dict(method=method, condition=cond, seed=seed, wind=w, latency=0, summary=split_summary(ms))
                store("robust", name, rec)
                log(f"[robust] {name}: ID {rec['summary']['id_success']:.2f} OOD {rec['summary']['ood_success']:.2f}")


# ============================================================================ F: follow-ups (state coverage)
DART_SIGMAS = (0.05, 0.1, 0.15, 0.25, 0.4)


def exp_extra(ctx):
    """(1) DART noise-level sweep; (2) DAgger with noise injection in its rollouts.

    Question: is DAgger's OOD gap a *state-coverage* problem (fixable by perturbations) or a
    *task-distribution* problem (needs OOD demonstrations)?
    """
    from imitation_learning.rollout import save_episodes
    from imitation_learning.sim.scenarios import make_split

    for sigma in DART_SIGMAS:
        path = DATA / f"demos_dart_{sigma:.2f}.npz"
        if sigma == 0.15:
            pool = ctx.dart
        elif path.exists():
            pool = load_episodes(path)
        else:
            pool = ctx.R.run(specs_for(make_split(TRAIN_FAMILIES, 40, 0), OBS, beta=1.0, expert_noise=sigma))
            save_episodes(path, pool)
        for seed in SEEDS:
            name = f"dart_sigma{sigma:.2f}_s{seed}"
            if cached("extra", name):
                continue
            pol, h = train_policy("mlp", ctx.subset(pool, MAIN_BUDGET_EPS, seed), OBS, seed=seed)
            ms = ctx.eval(pol.state())
            rec = dict(method="dart", sigma=sigma, seed=seed, n_labels=h["n_labels"], val_mse=offline_mse(pol, ctx.val, OBS), summary=split_summary(ms), episodes=ms)
            store("extra", name, rec)
            log(f"[extra] {name}: {rec['summary']['id_success']:.2f} / {rec['summary']['ood_success']:.2f}")
    for seed in SEEDS:
        name = f"dagger_noise0.15_s{seed}"
        if cached("extra", name):
            continue
        dcfg = replace(DCFG, noise=0.15)
        pol, curve = run_dagger_rec(ctx, "mlp", seed, dcfg=dcfg)
        ms = ctx.eval(pol.state())
        rec = dict(method="dagger_noise", sigma=0.15, seed=seed, n_labels=curve[-1]["n_labels"], val_mse=offline_mse(pol, ctx.val, OBS), summary=split_summary(ms), episodes=ms)
        store("extra", name, rec, pol.state())
        log(f"[extra] {name}: {rec['summary']['id_success']:.2f} / {rec['summary']['ood_success']:.2f}")


# ============================================================================ G: action chunking + dropout augmentation
DROPS = (0.0, 0.1, 0.3, 0.5)


def exp_extra2(ctx):
    """(1) ACT-style action chunking with temporal ensembling (BC / DART data, H = 5, 10).
    (2) Detection-dropout augmentation (p = 0.2, labels unchanged, no extra expert queries) for
        BC, DART and DAgger, evaluated under 0-50 % missed detections."""
    runs = []
    for seed in SEEDS:
        runs += [(f"bc_chunk{h}_s{seed}", "bc", dict(chunk=h), seed) for h in (5, 10)]
        runs += [(f"dart_chunk5_s{seed}", "dart", dict(chunk=5), seed)]
        runs += [(f"{st}_aug0.2_s{seed}", st, dict(aug_dropout=0.2), seed) for st in ("bc", "dart", "dagger")]
    for name, strat, kw, seed in runs:
        if cached("extra2", name):
            continue
        t0 = time.time()
        if strat == "dagger":
            pol, curve = run_dagger_rec(ctx, "mlp", seed, **kw)
            n_lab = curve[-1]["n_labels"]
        else:
            pol, h = train_bc_like(ctx, "mlp", strat, MAIN_BUDGET_EPS, seed, **kw)
            n_lab = h["n_labels"]
        res = {}
        for p in DROPS if "aug_dropout" in kw else (0.0,):
            res[f"drop{p}"] = split_summary(ctx.eval(pol.state(), replace(OBS, dropout=p)))
        rec = dict(name=name, strategy=strat, seed=seed, n_labels=n_lab, val_mse=offline_mse(pol, ctx.val, OBS), summary=res["drop0.0"], by_dropout=res, wall=time.time() - t0, **kw)
        store("extra2", name, rec, pol.state())
        log(f"[extra2] {name}: " + " ".join(f"{k}={v['id_success']:.2f}/{v['ood_success']:.2f}" for k, v in res.items()))
    # baselines (no augmentation) under dropout for the 3rd seed (robust exp. has seeds 0, 1)
    for st in ("bc", "dart", "dagger"):
        name = f"{st}_noaug_drops_s2"
        if cached("extra2", name):
            continue
        with open(MODELS / f"main__mlp_{st}_s2.pkl", "rb") as f:
            stt = pickle.load(f)
        res = {f"drop{p}": split_summary(ctx.eval(stt, replace(OBS, dropout=p))) for p in DROPS}
        store("extra2", name, dict(name=name, strategy=st, seed=2, summary=res["drop0.0"], by_dropout=res))
        log(f"[extra2] {name} done")


def exp_robust_ppo(ctx):
    """Same robustness conditions as E4 for the PPO-fine-tuned BC+DART policy (seed 0)."""
    path = MODELS / "ppo__finetune_s0.pkl"
    if not path.exists():
        return
    with open(path, "rb") as f:
        st = pickle.load(f)
    for cond, kw, lat in ROBUST:
        name = f"ppo_finetune_{cond}_s0"
        if not cached("robust", name):
            ms = ctx.eval(st, replace(OBS, **kw), latency=lat)
            store("robust", name, dict(method="ppo_finetune", condition=cond, seed=0, latency=lat, summary=split_summary(ms)))
            log(f"[robust] {name}")
    for cond, w in WIND:
        name = f"ppo_finetune_{cond}_s0"
        if not cached("robust", name):
            ms = ctx.eval(st, OBS, wind=w)
            store("robust", name, dict(method="ppo_finetune", condition=cond, seed=0, wind=w, summary=split_summary(ms)))
            log(f"[robust] {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["main", "budget", "ablation", "robust", "extra", "extra2", "robust_ppo", "all"])
    args = ap.parse_args()
    ctx = Ctx()
    try:
        todo = ["main", "budget", "ablation", "robust"] if args.exp == "all" else [args.exp]
        for e in todo:
            log(f"===== experiment {e}")
            {"main": exp_main, "budget": exp_budget, "ablation": exp_ablation, "robust": exp_robust, "extra": exp_extra, "extra2": exp_extra2, "robust_ppo": exp_robust_ppo}[e](ctx)
    finally:
        ctx.R.close()


if __name__ == "__main__":
    main()
