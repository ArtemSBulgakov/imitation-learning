"""Aggregate experiment JSONs into tables (results/tables.md) and figures (results/figures)."""

from __future__ import annotations

import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from imitation_learning.paths import EXPS, FIGS, RESULTS
from imitation_learning.sim.scenarios import OOD_FAMILIES, TRAIN_FAMILIES
from imitation_learning.viz.style import apply_style

from imitation_learning.scripts.collect_demos import test_splits  # noqa: E402

apply_style()
N_ID, N_OOD = (len(x) for x in test_splits())
STRAT_NAME = {"bc": "BC", "dart": "BC+DART", "dagger": "DAgger"}
KIND_NAME = {"mlp": "MLP", "linear": "Linear", "knn": "kNN"}
SCOL = {"BC": "#e63946", "BC+DART": "#f4a261", "DAgger": "#2a9d8f", "Expert": "#2b2d42"}


def load(exp):
    d = EXPS / exp
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))] if d.exists() else []


def ms(x):
    x = np.asarray(x, float)
    return f"{np.nanmean(x):.2f} ± {np.nanstd(x):.2f}" if len(x) > 1 else f"{np.nanmean(x):.2f}"


def pct(x):
    x = 100 * np.asarray(x, float)
    return f"{np.nanmean(x):.0f} ± {np.nanstd(x):.0f}" if len(x) > 1 else f"{np.nanmean(x):.0f}"


def main():
    tables = []
    main_runs = load("main")
    expert = next((r for r in main_runs if r["kind"] == "expert"), None)
    runs = [r for r in main_runs if r["kind"] != "expert"]

    # ------------------------------------------------------------------ E1 table
    if runs:
        rows = []
        for r in runs:
            s = r["summary"]
            rows.append(
                dict(
                    policy=KIND_NAME[r["kind"]],
                    data=STRAT_NAME[r["strategy"]],
                    seed=r["seed"],
                    labels=r["n_labels"],
                    val_mse=r["val_mse"],
                    **s,
                )
            )
        df = pd.DataFrame(rows)
        df.to_csv(RESULTS / "main_runs.csv", index=False)
        g = df.groupby(["policy", "data"], sort=False)
        lines = [
            "| Policy | Data | Labels | Val action-MSE | ID success % | OOD success % | ID pos.err [m] | OOD pos.err [m] | ID visibility % | OOD visibility % |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        order = [(k, s) for k in ("MLP", "Linear", "kNN") for s in ("BC", "BC+DART", "DAgger")]
        for k, s in order:
            if (k, s) not in g.groups:
                continue
            x = g.get_group((k, s))
            lines.append(
                f"| {k} | {s} | {int(x.labels.mean())} | {x.val_mse.mean():.4f} | {pct(x.id_success)} | {pct(x.ood_success)} | "
                f"{ms(x.id_pos_err)} | {ms(x.ood_pos_err)} | {pct(x.id_visibility)} | {pct(x.ood_visibility)} |"
            )
        if expert:
            s = expert["summary"]
            lines.append(
                f"| **Expert** (privileged) | — | — | 0 | {100 * s['id_success']:.0f} | {100 * s['ood_success']:.0f} | {s['id_pos_err']:.2f} | {s['ood_pos_err']:.2f} | {100 * s['id_visibility']:.0f} | {100 * s['ood_visibility']:.0f} |"
            )
        tables.append("## E1. Main comparison (mean ± std over seeds)\n\n" + "\n".join(lines))

        # figure: success bars
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
        for ax, split in zip(axes, ("id", "ood")):
            kinds = ["kNN", "Linear", "MLP"]
            strats = ["BC", "BC+DART", "DAgger"]
            w = 0.26
            for j, st in enumerate(strats):
                means, stds = [], []
                for k in kinds:
                    x = df[(df.policy == k) & (df.data == st)][f"{split}_success"] * 100
                    means.append(x.mean() if len(x) else np.nan)
                    stds.append(x.std(ddof=0) if len(x) > 1 else 0)
                xs = np.arange(len(kinds)) + (j - 1) * w
                ax.bar(xs, means, w, yerr=stds, color=SCOL[st], label=st, capsize=3, error_kw=dict(lw=1, ecolor="#333"))
                for xx, m in zip(xs, means):
                    if np.isfinite(m):
                        ax.text(xx, 3, f"{m:.0f}", ha="center", fontsize=10, color="white", weight="bold")
            if expert:
                ax.axhline(100 * expert["summary"][f"{split}_success"], color=SCOL["Expert"], ls="--", lw=1, label="Expert (privileged)")
            ax.set_xticks(range(len(kinds)), kinds)
            ax.set_title(("In-distribution" if split == "id" else "Out-of-distribution") + " target motion")
            ax.set_ylim(0, 112)
        axes[0].set_ylabel("closed-loop success rate [%]")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncols=4, bbox_to_anchor=(0.5, 0.93), fontsize=10)
        nseed = df.groupby(["policy", "data"]).size()
        fig.suptitle(f"Policy class × data-collection strategy (equal budget ≈ 60k expert labels; MLP {nseed.max()} seeds, kNN/Linear {nseed.min()} seeds)", y=1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(FIGS / "e1_success.png", dpi=170)
        plt.close(fig)

        # per-family heatmap (MLP)
        fam_rows = []
        for r in runs:
            if r["kind"] != "mlp":
                continue
            for e in r["episodes"]:
                fam_rows.append(dict(method=STRAT_NAME[r["strategy"]], family=e["family"], success=e["success"], pos_err=e["pos_err"], fail=e["fail_reason"]))
        if expert:
            for e in expert["episodes"]:
                fam_rows.append(dict(method="Expert", family=e["family"], success=e["success"], pos_err=e["pos_err"], fail=e["fail_reason"]))
        fdf = pd.DataFrame(fam_rows)
        fams = list(TRAIN_FAMILIES) + list(OOD_FAMILIES)
        meth = [m for m in ("BC", "BC+DART", "DAgger", "Expert") if m in set(fdf.method)]
        H = fdf.pivot_table(index="method", columns="family", values="success", aggfunc="mean").reindex(index=meth, columns=fams) * 100
        fig, ax = plt.subplots(figsize=(11, 2.9))
        im = ax.imshow(H.values, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(fams)), fams)
        ax.set_yticks(range(len(meth)), meth)
        ax.grid(False)
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                ax.text(j, i, f"{H.values[i, j]:.0f}", ha="center", va="center", fontsize=9)
        ax.axvline(len(TRAIN_FAMILIES) - 0.5, color="k", lw=2)
        ax.text(2, -0.8, "in-distribution", ha="center", fontsize=10)
        ax.text(len(TRAIN_FAMILIES) + 1.5, -0.8, "out-of-distribution", ha="center", fontsize=10)
        plt.colorbar(im, ax=ax, label="success %")
        ax.set_title("MLP policies: success rate per target-motion family (3 seeds × 12 scenarios)", pad=22)
        fig.tight_layout()
        fig.savefig(FIGS / "e1_family_heatmap.png", dpi=170)
        plt.close(fig)
        fr = fdf.groupby(["method", "fail"]).size().unstack(fill_value=0)
        tables.append("## E1b. Failure reasons (MLP, all test episodes, all seeds)\n\n" + fr.to_markdown())
        tables.append("## E1c. Success % per family (MLP)\n\n" + H.round(0).to_markdown())

    # ------------------------------------------------------------------ E2 budget
    bud = load("budget")
    dag_curves = [r for r in runs if r["kind"] == "mlp" and r["strategy"] == "dagger" and r.get("curve")]
    if bud or dag_curves:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
        lines = ["| Method | Labels | ID success % | OOD success % | Val MSE |", "|---|---|---|---|---|"]
        for ax, split in zip(axes, ("id", "ood")):
            for st in ("bc", "dart"):
                agg = defaultdict(list)
                for r in bud:
                    if r["strategy"] == st:
                        agg[r["n_labels"] // 1000 * 1000].append((r["summary"][f"{split}_success"], r["val_mse"]))
                if not agg:
                    continue
                L = sorted(agg)
                m = np.array([np.mean([a for a, _ in agg[l]]) for l in L]) * 100
                s = np.array([np.std([a for a, _ in agg[l]]) for l in L]) * 100
                ax.plot(L, m, "o-", color=SCOL[STRAT_NAME[st]], label=STRAT_NAME[st])
                ax.fill_between(L, m - s, m + s, color=SCOL[STRAT_NAME[st]], alpha=0.15)
                if split == "id":
                    for l in L:
                        oo = [r["summary"]["ood_success"] for r in bud if r["strategy"] == st and r["n_labels"] // 1000 * 1000 == l]
                        lines.append(f"| {STRAT_NAME[st]} | {l} | {pct([a for a, _ in agg[l]])} | {pct(oo)} | {np.mean([v for _, v in agg[l]]):.4f} |")
            if dag_curves:
                its = sorted({c["iter"] for r in dag_curves for c in r["curve"]})
                L = [np.mean([c["n_labels"] for r in dag_curves for c in r["curve"] if c["iter"] == i]) for i in its]
                vals = [[c[f"{split}_success"] for r in dag_curves for c in r["curve"] if c["iter"] == i] for i in its]
                m = np.array([np.mean(v) for v in vals]) * 100
                s = np.array([np.std(v) for v in vals]) * 100
                ax.plot(L, m, "s-", color=SCOL["DAgger"], label="DAgger (per iteration)")
                ax.fill_between(L, m - s, m + s, color=SCOL["DAgger"], alpha=0.15)
                if split == "id":
                    for i, l, v in zip(its, L, vals):
                        oo = [c["ood_success"] for r in dag_curves for c in r["curve"] if c["iter"] == i]
                        lines.append(f"| DAgger it.{i} | {int(l)} | {pct(v)} | {pct(oo)} | — |")
            ax.set_xscale("log")
            ax.set_xlabel("expert labels (log scale)")
            ax.set_title(("In-distribution" if split == "id" else "Out-of-distribution") + " test")
            ax.set_ylim(-3, 105)
        axes[0].set_ylabel("success rate [%]")
        axes[0].legend(loc="lower right")
        fig.suptitle("Sample efficiency: success vs. number of expert labels (MLP, 3 seeds)")
        fig.tight_layout()
        fig.savefig(FIGS / "e2_budget.png", dpi=170)
        plt.close(fig)
        tables.append("## E2. Label budget (MLP)\n\n" + "\n".join(lines))

    # ------------------------------------------------------------------ E3 ablation
    abl = load("ablation")
    if abl:
        order = ["K1", "K4", "K8", "K4+prev_action", "K4-no_velocity"]
        lines = ["| Observation | Data | ID success % | OOD success % | ID pos.err | Val MSE |", "|---|---|---|---|---|---|"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
        for ax, split in zip(axes, ("id", "ood")):
            w = 0.38
            for j, st in enumerate(("bc", "dagger")):
                means, stds = [], []
                for a in order:
                    x = [r["summary"][f"{split}_success"] * 100 for r in abl if r["ablation"] == a and r["strategy"] == st]
                    means.append(np.mean(x) if x else np.nan)
                    stds.append(np.std(x) if x else 0)
                xs = np.arange(len(order)) + (j - 0.5) * w
                ax.bar(xs, means, w, yerr=stds, color=SCOL[STRAT_NAME[st]], label=STRAT_NAME[st], capsize=3, error_kw=dict(lw=1, ecolor="#333"))
                for xx, m in zip(xs, means):
                    if np.isfinite(m):
                        ax.text(xx, 3, f"{m:.0f}", ha="center", fontsize=10, color="white", weight="bold")
            ax.set_xticks(range(len(order)), [o.replace("K4+prev_action", "K4 + prev.\naction").replace("K4-no_velocity", "K4 − velocity\nestimate") for o in order], fontsize=9)
            ax.set_title(("In-distribution" if split == "id" else "Out-of-distribution") + " test")
            ax.set_ylim(0, 112)
        axes[0].set_ylabel("success rate [%]")
        axes[0].legend(loc="upper left")
        fig.suptitle("Observation design: history length, previous action, velocity estimate (MLP, 2 seeds)")
        fig.tight_layout()
        fig.savefig(FIGS / "e3_ablation.png", dpi=170)
        plt.close(fig)
        for a in order:
            for st in ("bc", "dagger"):
                x = [r for r in abl if r["ablation"] == a and r["strategy"] == st]
                if x:
                    lines.append(
                        f"| {a} | {STRAT_NAME[st]} | {pct([r['summary']['id_success'] for r in x])} | {pct([r['summary']['ood_success'] for r in x])} | "
                        f"{ms([r['summary']['id_pos_err'] for r in x])} | {np.nanmean([r['val_mse'] for r in x]):.4f} |"
                    )
        tables.append("## E3. Observation ablation\n\n" + "\n".join(lines))

    # ------------------------------------------------------------------ E4 robustness
    rob = load("robust")
    if rob:
        meth_name = {"mlp_bc": "BC", "mlp_dart": "BC+DART", "mlp_dagger": "DAgger", "expert": "Expert"}
        groups = [
            ("detector noise σ (u, v)", [("clean", 0), ("pix0.02", 0.02), ("pix0.05", 0.05), ("pix0.10", 0.10)]),
            ("missed detections", [("clean", 0), ("drop0.1", 0.1), ("drop0.3", 0.3), ("drop0.5", 0.5)]),
            ("action latency [ms]", [("clean", 0), ("lat50ms", 50), ("lat100ms", 100), ("lat200ms", 200)]),
            ("wind gusts σ [N]", [("clean", 0), ("wind1N", 1), ("wind2N", 2), ("wind4N", 4)]),
        ]
        fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), sharey=True)
        lines = ["| Condition | " + " | ".join(f"{meth_name[m]} ID / OOD %" for m in ("mlp_bc", "mlp_dart", "mlp_dagger", "expert")) + " |", "|---|---|---|---|---|"]
        for row, split in enumerate(("id", "ood")):
            for col, (title, conds) in enumerate(groups):
                ax = axes[row, col]
                for m in ("mlp_bc", "mlp_dart", "mlp_dagger", "expert"):
                    xs, ys, es = [], [], []
                    for c, xv in conds:
                        v = [r["summary"][f"{split}_success"] * 100 for r in rob if r["method"] == m and r["condition"] == c]
                        if v:
                            xs.append(xv)
                            ys.append(np.mean(v))
                            es.append(np.std(v))
                    if xs:
                        ax.errorbar(xs, ys, yerr=es, marker="o", color=SCOL[meth_name[m]], label=meth_name[m], capsize=3, ls="--" if m == "expert" else "-")
                ax.set_title(f"{title} — {'ID' if split == 'id' else 'OOD'}")
                ax.set_ylim(-3, 105)
            axes[row, 0].set_ylabel("success rate [%]")
        axes[0, 0].legend(fontsize=9)
        fig.suptitle("Robustness at test time (policies trained on clean data, 2 seeds)")
        fig.tight_layout()
        fig.savefig(FIGS / "e4_robustness.png", dpi=170)
        plt.close(fig)
        conds = list(dict.fromkeys(r["condition"] for r in rob))
        for c in conds:
            cells = []
            for m in ("mlp_bc", "mlp_dart", "mlp_dagger", "expert"):
                v = [r["summary"] for r in rob if r["method"] == m and r["condition"] == c]
                cells.append(f"{100 * np.mean([s['id_success'] for s in v]):.0f} / {100 * np.mean([s['ood_success'] for s in v]):.0f}" if v else "—")
            lines.append(f"| {c} | " + " | ".join(cells) + " |")
        tables.append("## E4. Robustness (success %, ID / OOD)\n\n" + "\n".join(lines))

    # ------------------------------------------------------------------ E5 offline vs online
    pts = []
    def overall(sm):
        return (N_ID * sm["id_success"] + N_OOD * sm["ood_success"]) / (N_ID + N_OOD)

    for r in runs:
        pts.append((r["val_mse"], overall(r["summary"]), STRAT_NAME[r["strategy"]], KIND_NAME[r["kind"]]))
    for r in bud:
        pts.append((r["val_mse"], overall(r["summary"]), STRAT_NAME[r["strategy"]], "MLP"))
    for r in abl:
        if np.isfinite(r.get("val_mse", np.nan)) and r.get("ablation") != "K4":
            pts.append((r["val_mse"], overall(r["summary"]), STRAT_NAME[r["strategy"]], "MLP"))
    rho = np.nan
    if pts:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        mk = {"MLP": "o", "Linear": "s", "kNN": "^"}
        seen = set()
        for v, s, st, k in pts:
            lab = f"{st} / {k}"
            ax.scatter(v, 100 * s, color=SCOL[st], marker=mk[k], s=40, alpha=0.8, edgecolor="k", lw=0.4, label=lab if lab not in seen else None)
            seen.add(lab)
        ax.set_xscale("log")
        ax.set_xlabel("offline action MSE on held-out expert demos (log)")
        ax.set_ylabel(f"closed-loop success, all {N_ID + N_OOD} test episodes [%]")
        v = np.log10([p[0] for p in pts])
        s = np.array([p[1] for p in pts])
        rho = pd.Series(v).corr(pd.Series(s), method="spearman")
        ax.set_title(f"Offline error does not predict closed-loop success (Spearman ρ = {rho:.2f})")
        ax.legend(fontsize=8, ncols=2)
        fig.tight_layout()
        fig.savefig(FIGS / "e5_offline_vs_online.png", dpi=170)
        plt.close(fig)
        tables.append(f"## E5. Offline vs online\n\nSpearman correlation between log val-MSE and overall (ID+OOD) success over {len(pts)} trained policies: ρ = {rho:.3f}")

    # ------------------------------------------------------------------ E7 follow-up: state coverage
    extra = load("extra")
    summary = {}
    if extra:
        sig = sorted({r["sigma"] for r in extra if r["method"] == "dart"})
        lines = ["| Data | σ | ID success % | OOD success % | ID pos.err | OOD pos.err | Val MSE |", "|---|---|---|---|---|---|---|"]
        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        for split, mk, ls in (("id", "o", "-"), ("ood", "s", "--")):
            m = [np.mean([r["summary"][f"{split}_success"] for r in extra if r["method"] == "dart" and r["sigma"] == x]) * 100 for x in sig]
            sd = [np.std([r["summary"][f"{split}_success"] for r in extra if r["method"] == "dart" and r["sigma"] == x]) * 100 for x in sig]
            ax.errorbar(sig, m, yerr=sd, marker=mk, ls=ls, color=SCOL["BC+DART"], capsize=3, label=f"BC+DART, {split.upper()}")
        bc = [r for r in runs if r["kind"] == "mlp" and r["strategy"] == "bc"]
        dg = [r for r in runs if r["kind"] == "mlp" and r["strategy"] == "dagger"]
        dn = [r for r in extra if r["method"] == "dagger_noise"]
        for nm, rr, col, x0 in (("BC (σ=0)", bc, SCOL["BC"], 0.0), ("DAgger", dg, SCOL["DAgger"], 0.0), ("DAgger + noise σ=0.15", dn, "#264653", 0.15)):
            if not rr:
                continue
            for split, mk in (("id", "o"), ("ood", "s")):
                v = np.array([r["summary"][f"{split}_success"] for r in rr]) * 100
                ax.errorbar([x0 + (0.004 if "DAgger" in nm else 0)], [v.mean()], yerr=[v.std()], marker=mk, color=col, ms=9, mfc="white" if split == "ood" else col, capsize=3, ls="none", label=f"{nm}, {split.upper()}")
        ax.set_xlabel("noise std σ injected into executed actions (normalised units)")
        ax.set_ylabel("success rate [%]")
        ax.set_ylim(-3, 105)
        ax.legend(fontsize=8, ncols=2, loc="lower right")
        ax.set_title("State coverage: noise injection vs. on-policy data (MLP, 60k labels)")
        fig.tight_layout()
        fig.savefig(FIGS / "e7_coverage.png", dpi=170)
        plt.close(fig)
        for x in sig:
            rr = [r for r in extra if r["method"] == "dart" and r["sigma"] == x]
            lines.append(
                f"| BC+DART | {x:.2f} | {pct([r['summary']['id_success'] for r in rr])} | {pct([r['summary']['ood_success'] for r in rr])} | "
                f"{ms([r['summary']['id_pos_err'] for r in rr])} | {ms([r['summary']['ood_pos_err'] for r in rr])} | {np.mean([r['val_mse'] for r in rr]):.4f} |"
            )
        if dn:
            lines.append(
                f"| DAgger + noise | 0.15 | {pct([r['summary']['id_success'] for r in dn])} | {pct([r['summary']['ood_success'] for r in dn])} | "
                f"{ms([r['summary']['id_pos_err'] for r in dn])} | {ms([r['summary']['ood_pos_err'] for r in dn])} | {np.mean([r['val_mse'] for r in dn]):.4f} |"
            )
        tables.append("## E7. State coverage follow-up (DART σ sweep, DAgger + noise)\n\n" + "\n".join(lines))
        summary["extra"] = {
            f"dart_{x:.2f}": {k: float(np.mean([r["summary"][k] for r in extra if r["method"] == "dart" and r["sigma"] == x])) for k in ("id_success", "ood_success", "id_pos_err", "ood_pos_err")}
            for x in sig
        }
        if dn:
            summary["extra"]["dagger_noise"] = {k: float(np.mean([r["summary"][k] for r in dn])) for k in ("id_success", "ood_success", "id_pos_err", "ood_pos_err")}

    if runs:
        summary["main"] = {}
        for (k, st), x in df.groupby(["policy", "data"]):
            summary["main"][f"{k}/{st}"] = {c: float(x[c].mean()) for c in ("id_success", "ood_success", "id_pos_err", "ood_pos_err", "id_visibility", "ood_visibility", "val_mse", "id_jerk", "id_center_err")}
            summary["main"][f"{k}/{st}"].update({c + "_std": float(x[c].std(ddof=0)) for c in ("id_success", "ood_success")})
            summary["main"][f"{k}/{st}"]["n_seeds"] = int(len(x))
        if expert:
            summary["main"]["Expert"] = expert["summary"]

    # ------------------------------------------------------------------ E8/E9: action chunking, dropout augmentation
    ex2 = load("extra2")
    if ex2:
        lines = ["| Method | Seeds | ID success % | OOD success % | ID pos.err | OOD pos.err | jerk (ID) |", "|---|---|---|---|---|---|---|"]
        groups = [("BC (H=1)", [r for r in runs if r["kind"] == "mlp" and r["strategy"] == "bc" and r["seed"] < 3])]
        groups += [(f"BC, chunk H={h}", [r for r in ex2 if r.get("chunk") == h and r["strategy"] == "bc"]) for h in (5, 10)]
        groups += [("DART (H=1)", [r for r in runs if r["kind"] == "mlp" and r["strategy"] == "dart" and r["seed"] < 3])]
        groups += [("DART, chunk H=5", [r for r in ex2 if r.get("chunk") == 5 and r["strategy"] == "dart"])]
        summary["chunking"] = {}
        for nm, rr in groups:
            if not rr:
                continue
            lines.append(
                f"| {nm} | {len(rr)} | {pct([r['summary']['id_success'] for r in rr])} | {pct([r['summary']['ood_success'] for r in rr])} | "
                f"{ms([r['summary']['id_pos_err'] for r in rr])} | {ms([r['summary']['ood_pos_err'] for r in rr])} | {np.mean([r['summary']['id_jerk'] for r in rr]):.4f} |"
            )
            summary["chunking"][nm] = {k: float(np.mean([r["summary"][k] for r in rr])) for k in ("id_success", "ood_success", "id_pos_err", "ood_pos_err")}
        tables.append("## E8. Action chunking (ACT-style temporal ensembling, MLP, 60k labels)\n\n" + "\n".join(lines))

        # dropout augmentation vs. no augmentation, evaluated under missed detections
        rob_d = {"clean": 0.0, "drop0.1": 0.1, "drop0.3": 0.3, "drop0.5": 0.5}
        lines = ["| Data | Augmentation | " + " | ".join(f"{int(100 * p)} % missed" for p in rob_d.values()) + " |", "|---|---|---|---|---|---|"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
        summary["augmentation"] = {}
        for st, nm in (("bc", "BC"), ("dart", "BC+DART"), ("dagger", "DAgger")):
            base = {}
            for cond, p in rob_d.items():
                v = [r["summary"] for r in rob if r["method"] == f"mlp_{st}" and r["condition"] == cond]
                v += [r["by_dropout"][f"drop{p}"] for r in ex2 if r.get("name") == f"{st}_noaug_drops_s2"]
                base[p] = v
            aug = {p: [r["by_dropout"][f"drop{p}"] for r in ex2 if r.get("aug_dropout") and r["strategy"] == st] for p in rob_d.values()}
            for tag, dd, ls in (("no aug.", base, "--"), ("aug. p=0.2", aug, "-")):
                if not all(dd.values()):
                    continue
                lines.append(f"| {nm} | {tag} | " + " | ".join(f"{pct([x['id_success'] for x in dd[p]])} / {pct([x['ood_success'] for x in dd[p]])}" for p in rob_d.values()) + " |")
                summary["augmentation"][f"{nm} {tag}"] = {str(p): [float(np.mean([x["id_success"] for x in dd[p]])), float(np.mean([x["ood_success"] for x in dd[p]]))] for p in rob_d.values()}
                for ax, key in zip(axes, ("id_success", "ood_success")):
                    ax.plot([100 * p for p in rob_d.values()], [100 * np.mean([x[key] for x in dd[p]]) for p in rob_d.values()], marker="o", ls=ls, color=SCOL[nm], label=f"{nm}, {tag}")
        for ax, t in zip(axes, ("In-distribution", "Out-of-distribution")):
            ax.set_xlabel("missed detections at test time [%]")
            ax.set_title(t)
            ax.set_ylim(-3, 105)
        axes[0].set_ylabel("success rate [%]")
        axes[0].legend(fontsize=8)
        fig.suptitle("Detection-dropout augmentation (p = 0.2, no extra expert labels)")
        fig.tight_layout()
        fig.savefig(FIGS / "e9_augmentation.png", dpi=170)
        plt.close(fig)
        tables.append("## E9. Detection-dropout augmentation (success %, ID / OOD)\n\n" + "\n".join(lines))

    # ------------------------------------------------------------------ E10: PPO
    ppo = load("ppo")
    if ppo:
        lines = ["| Method | Expert labels | Env. steps | ID success % | OOD success % | ID pos.err | OOD pos.err |", "|---|---|---|---|---|---|---|"]
        fig, ax = plt.subplots(figsize=(8, 4.3))
        summary["ppo"] = {}
        for r in ppo:
            s_ = r["summary"]
            nm = "PPO from scratch" if r["mode"] == "scratch" else "BC+DART → PPO fine-tune"
            lines.append(f"| {nm} | {r['expert_labels']} | {r['env_steps'] / 1e6:.1f} M | {100 * s_['id_success']:.0f} | {100 * s_['ood_success']:.0f} | {s_['id_pos_err']:.2f} | {s_['ood_pos_err']:.2f} |")
            summary["ppo"][r["mode"]] = {k: float(s_[k]) for k in ("id_success", "ood_success", "id_pos_err", "ood_pos_err")} | {"env_steps": r["env_steps"]}
            c = [h for h in r["curve"] if "id_success" in h]
            ni, no = r["n_eval_id"], r["n_eval_ood"]
            ax.plot([h["steps"] / 1e6 for h in c], [100 * (h["id_success"] * ni + h["ood_success"] * no) / (ni + no) for h in c], marker="o", label=nm)
        md = summary.get("main", {})
        if "MLP/BC+DART" in md:
            lines.append(f"| BC+DART (reference) | 60000 | 0 | {100 * md['MLP/BC+DART']['id_success']:.0f} | {100 * md['MLP/BC+DART']['ood_success']:.0f} | {md['MLP/BC+DART']['id_pos_err']:.2f} | {md['MLP/BC+DART']['ood_pos_err']:.2f} |")
        ax.set_xlabel("environment steps [M] (20 Hz control steps)")
        ax.set_ylabel("success on the small eval subset [%]")
        ax.set_ylim(-3, 105)
        ax.legend()
        ax.set_title("PPO learning curves")
        fig.tight_layout()
        fig.savefig(FIGS / "e10_ppo.png", dpi=170)
        plt.close(fig)
        tables.append("## E10. PPO baselines\n\n" + "\n".join(lines))
        rp = [r for r in rob if r["method"] == "ppo_finetune"]
        if rp:
            lines = ["| Condition | BC+DART (seed 0) | BC+DART → PPO (seed 0) | Expert |", "|---|---|---|---|"]
            summary["ppo_robust"] = {}
            for r in rp:
                c = r["condition"]
                d = [x["summary"] for x in rob if x["method"] == "mlp_dart" and x["condition"] == c and x["seed"] == 0]
                e = [x["summary"] for x in rob if x["method"] == "expert" and x["condition"] == c]
                fmt = lambda v: f"{100 * v['id_success']:.0f} / {100 * v['ood_success']:.0f}"  # noqa: E731
                lines.append(f"| {c} | {fmt(d[0]) if d else '—'} | {fmt(r['summary'])} | {fmt(e[0]) if e else '—'} |")
                summary["ppo_robust"][c] = [r["summary"]["id_success"], r["summary"]["ood_success"]] + ([d[0]["id_success"], d[0]["ood_success"]] if d else [])
            tables.append("## E10b. Robustness of the PPO-fine-tuned policy (success %, ID / OOD)\n\n" + "\n".join(lines))

    # ------------------------------------------------------------------ machine-readable summary
    if runs:
        summary["main"] = {}
        for (k, st), x in df.groupby(["policy", "data"]):
            summary["main"][f"{k}/{st}"] = {c: float(x[c].mean()) for c in ("id_success", "ood_success", "id_pos_err", "ood_pos_err", "id_visibility", "ood_visibility", "val_mse", "id_jerk", "id_center_err")}
            summary["main"][f"{k}/{st}"].update({c + "_std": float(x[c].std(ddof=0)) for c in ("id_success", "ood_success")})
            summary["main"][f"{k}/{st}"]["n_seeds"] = int(len(x))
        if expert:
            summary["main"]["Expert"] = expert["summary"]
    if pts:
        summary["offline_online_spearman"] = float(rho)
        summary["n_policies_scatter"] = len(pts)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
    (RESULTS / "tables.md").write_text("\n\n".join(tables) + "\n")
    print("\n\n".join(tables))


if __name__ == "__main__":
    main()
