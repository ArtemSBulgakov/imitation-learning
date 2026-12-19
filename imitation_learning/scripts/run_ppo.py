"""PPO baselines (reinforcement learning, no demonstrations needed for 'scratch').

    uv run python -m imitation_learning.scripts.run_ppo scratch  --steps 6000000
    uv run python -m imitation_learning.scripts.run_ppo finetune --steps 1500000   # init = BC+DART policy

Results: results/experiments/ppo/<name>.json, policy: results/models/ppo__<name>.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
import time

from imitation_learning.learning.features import ObsConfig
from imitation_learning.learning.policies import Normalizer, load_policy
from imitation_learning.learning.ppo import PPOConfig, train_ppo
from imitation_learning.learning.train import build_xy, offline_mse
from imitation_learning.paths import DATA, EXPS, MODELS
from imitation_learning.rollout import Runner, episode_metrics, load_episodes, specs_for
from imitation_learning.scripts.collect_demos import test_splits
from imitation_learning.scripts.experiments import split_summary
from imitation_learning.sim.scenarios import TRAIN_FAMILIES, Scenario

OBS = ObsConfig(history=4, stride=2)
PPO_SEED0 = 40_000  # training scenarios, disjoint from demos (0-39), val (900+), test (5000+), DAgger (20000+)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scratch", "finetune"])
    ap.add_argument("--steps", type=int, default=6_000_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    name = f"{args.mode}_s{args.seed}"
    out = EXPS / "ppo"
    out.mkdir(parents=True, exist_ok=True)

    tid, tood = test_splits()
    small = [s for s in tid if s.seed < 5003] + [s for s in tood if s.seed < 5002]  # quick curve eval

    if args.mode == "finetune":
        with open(MODELS / f"main__mlp_dart_s{args.seed}.pkl", "rb") as f:
            init = load_policy(pickle.load(f))
        norm = init.norm
        cfg = PPOConfig(total_steps=args.steps, lr_actor=3e-5, log_std0=-2.3, critic_warmup_iters=3, seed=args.seed)
    else:
        init = None
        X, _ = build_xy(load_episodes(DATA / "demos_train.npz")[:50], OBS)  # input scaling only
        norm = Normalizer(X)
        cfg = PPOConfig(total_steps=args.steps, seed=args.seed)

    def scen_fn(it, k0, n):
        return [Scenario(TRAIN_FAMILIES[(k0 + k) % 5], PPO_SEED0 + 10_000 * args.seed + 200 * it + k0 + k) for k in range(n)]

    with Runner() as R:

        def eval_fn(st):
            eps = R.run(specs_for(small, OBS), st)
            return split_summary([episode_metrics(e) for e in eps])

        pol, hist = train_ppo(R, scen_fn, cfg, OBS, norm, init=init, eval_fn=eval_fn, log=log)
        eps = R.run(specs_for(tid + tood, OBS), pol.state())
    ms = [episode_metrics(e) for e in eps]
    rec = dict(
        mode=args.mode,
        seed=args.seed,
        env_steps=hist[-1]["steps"],
        expert_labels=0 if args.mode == "scratch" else 60_000,
        val_mse=offline_mse(pol, load_episodes(DATA / "demos_val.npz"), OBS),
        summary=split_summary(ms),
        episodes=ms,
        curve=hist,
        n_eval_id=sum(sc.family in TRAIN_FAMILIES for sc in small),
        n_eval_ood=sum(sc.family not in TRAIN_FAMILIES for sc in small),
        config=cfg.__dict__,
    )
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1, default=float))
    with open(MODELS / f"ppo__{name}.pkl", "wb") as f:
        pickle.dump(pol.state(), f)
    s = rec["summary"]
    log(f"[ppo] {name} final: ID {s['id_success']:.2f} OOD {s['ood_success']:.2f} pos.err {s['id_pos_err']:.2f}")


if __name__ == "__main__":
    main()
