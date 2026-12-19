"""Top-down plot of the target (car) motion families: ID (training) vs OOD (test-only)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from imitation_learning.control.expert import Expert
from imitation_learning.paths import FIGS
from imitation_learning.scripts.collect_demos import TEST_SEED0
from imitation_learning.sim.env import EnvConfig, FollowEnv
from imitation_learning.sim.scenarios import ALL_FAMILIES, OOD_FAMILIES, Scenario
from imitation_learning.viz.style import apply_style

apply_style()


def main():
    env = FollowEnv(EnvConfig(render=False))
    ex = Expert(env.cfg)
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.2))
    axes = axes.ravel()
    norm = plt.Normalize(0, 3.5)
    for i, fam in enumerate(ALL_FAMILIES):
        ax = axes[i if i < 5 else i + 1 - 1 + 0]
        ax = axes[i] if i < 5 else axes[i]
        env.reset(Scenario(fam, TEST_SEED0))
        P, V, D = [], [], []
        while not env.done:
            env.step(ex(env.privileged()))
            pc, _, vc = env.car_state()
            p, _, _, _ = env.drone_state()
            P.append(pc[:2])
            V.append(np.linalg.norm(vc[:2]))
            D.append(p[:2])
        P, V, D = np.array(P), np.array(V), np.array(D)
        seg = np.stack([P[:-1], P[1:]], 1)
        lc = LineCollection(seg, cmap="plasma", norm=norm, lw=3)
        lc.set_array(V[:-1])
        ax.add_collection(lc)
        ax.plot(D[:, 0], D[:, 1], color="#1d3557", lw=0.8, alpha=0.6)
        ax.plot(*P[0], "o", color="k", ms=5)
        ax.set_aspect("equal")
        ax.autoscale()
        ood = fam in OOD_FAMILIES
        ax.set_title(f"{fam}  ({'OOD test' if ood else 'train / ID test'})", color="#c1121f" if ood else "#1d3557")
        for sp in ax.spines.values():
            sp.set_color("#c1121f" if ood else "#999")
        ax.tick_params(labelsize=8)
    axes[-1].axis("off")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="plasma"), ax=axes[-1], fraction=0.6, location="left")
    cb.set_label("car speed [m/s]")
    axes[-1].text(0.45, 0.5, "thick: car path (colour = speed)\nthin: expert drone path\n\n30 s per episode", transform=axes[-1].transAxes, fontsize=11, va="center")
    fig.suptitle("Target-motion families (MuSHR car, physically simulated): 5 for training, 4 held out as OOD", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "scenario_families.png", dpi=160)


if __name__ == "__main__":
    main()
