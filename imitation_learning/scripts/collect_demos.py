"""Collect expert demonstrations and evaluate the expert on the test splits.

    uv run python -m imitation_learning.scripts.collect_demos [--per-family 40]

Outputs
    data/demos_train.npz        expert demonstrations (training families)
    data/demos_val.npz          held-out expert demonstrations (offline action-MSE)
    data/demos_dart.npz         demonstrations with DART-style noise injection
    results/checks/expert_eval.csv / expert_summary.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from imitation_learning.learning.features import ObsConfig
from imitation_learning.paths import CHECKS, DATA
from imitation_learning.rollout import Runner, episode_metrics, save_episodes, specs_for
from imitation_learning.sim.scenarios import OOD_FAMILIES, TRAIN_FAMILIES, make_split

TEST_SEED0 = 5000
VAL_SEED0 = 900


def test_splits(n_id=12, n_ood=12):
    return make_split(TRAIN_FAMILIES, n_id, TEST_SEED0), make_split(OOD_FAMILIES, n_ood, TEST_SEED0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=40)
    ap.add_argument("--dart-noise", type=float, default=0.15)
    args = ap.parse_args()
    obs = ObsConfig()
    with Runner() as R:
        t0 = time.time()
        train = R.run(specs_for(make_split(TRAIN_FAMILIES, args.per_family, 0), obs, beta=1.0))
        save_episodes(DATA / "demos_train.npz", train)
        print(f"train demos: {len(train)} episodes, {sum(len(e['raw']) for e in train)} labels, {time.time() - t0:.1f}s")
        val = R.run(specs_for(make_split(TRAIN_FAMILIES, 10, VAL_SEED0), obs, beta=1.0))
        save_episodes(DATA / "demos_val.npz", val)
        dart = R.run(specs_for(make_split(TRAIN_FAMILIES, args.per_family, 0), obs, beta=1.0, expert_noise=args.dart_noise))
        save_episodes(DATA / "demos_dart.npz", dart)
        print(f"DART demos: success={np.mean([e['success'] for e in dart]):.3f}")

        test_id, test_ood = test_splits()
        ev = R.run(specs_for(test_id + test_ood, obs, beta=1.0))
    rows = [episode_metrics(e) for e in train] + [episode_metrics(e) for e in ev]
    df = pd.DataFrame(rows)
    df["split"] = ["train"] * len(train) + ["test_id" if f in TRAIN_FAMILIES else "test_ood" for f in df["family"][len(train) :]]
    df.to_csv(CHECKS / "expert_eval.csv", index=False)
    summ = df.groupby(["split", "family"])[["success", "visibility", "pos_err", "dist_err", "center_err", "jerk"]].mean().round(4)
    print(summ.to_string())
    by_split = df.groupby("split")[["success", "visibility", "pos_err", "dist_err", "center_err"]].mean().round(4)
    print(by_split.to_string())
    with open(CHECKS / "expert_summary.json", "w") as f:
        json.dump({"by_split": by_split.to_dict(orient="index"), "by_family": summ.reset_index().to_dict(orient="records")}, f, indent=2)


if __name__ == "__main__":
    main()
