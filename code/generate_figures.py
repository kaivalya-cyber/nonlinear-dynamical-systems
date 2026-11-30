"""Generate the 6 reviewer-recommended figures from the consolidated CSVs in
``results/results v2/combined/``.

Figures produced (saved to ``figures/``):
    1. integrator_comparison.png
    2. algorithm_comparison_barchart.png
    3. dV_dt_distribution.png
    4. push_test_recovery_curve.png
    5. reward_to_lsr_dynamics.png
    6. state_space_heatmap.png
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
COMBINED_DIR = THIS_DIR / "results" / "results v2" / "combined"
FIG_DIR = THIS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SUBTITLE = "(Underactuated: 1D action, 6D state)"

# Stable color / linestyle maps
REWARD_COLORS = {
    "distance":      "#1f77b4",   # blue
    "sparse":        "#ff7f0e",   # orange
    "energy":        "#2ca02c",   # green
    "shaped_sparse": "#d62728",   # red
}
ALGO_LINESTYLES = {
    "ppo":  "-",
    "sac":  ":",
    "lqr":  "--",
}
INTEGRATOR_COLORS = {
    "euler": "#d62728",
    "rk4":   "#2ca02c",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV skipping the ``# underactuation_ratio=6`` metadata header."""
    return pd.read_csv(path, comment="#")


def _rolling_mean(x: np.ndarray, window: int = 20) -> np.ndarray:
    """Centered rolling mean with edge preservation."""
    if len(x) < window:
        return x.astype(float)
    s = pd.Series(x).rolling(window, min_periods=1, center=True).mean()
    return s.to_numpy()


def _load_all() -> dict[str, pd.DataFrame]:
    """Load all combined CSVs.

    Normalisation: LQR's per-row ``reward_type`` is the raw value ``"lqr"``
    (extracted from the filename stem). Rename it to ``"baseline"`` once here
    so every downstream figure reads it consistently.
    """
    out = {}
    for name in ("ppo", "sac", "lqr", "push_test", "integrator_comparison"):
        path = COMBINED_DIR / f"{name}_combined.csv"
        if path.exists():
            df = _read_csv(path)
            if name == "lqr" and "reward_type" in df.columns:
                df["reward_type"] = "baseline"
            out[name] = df
    return out


# ---------------------------------------------------------------------------
# Figure 1 — Integrator comparison (Euler vs RK4) on energy reward
# ---------------------------------------------------------------------------
def figure_integrator_comparison(data: dict[str, pd.DataFrame]) -> None:
    df = data["integrator_comparison"].copy()
    if df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5),
                             gridspec_kw={"width_ratios": [2, 1]})

    # Panel (a): learning curves — total_reward vs episode, per integrator
    ax = axes[0]
    eps = np.sort(df["episode"].unique())
    for method, sub in df.groupby("integrator"):
        # Aggregate mean ± std across seeds for every episode
        grp = sub.groupby("episode")["total_reward"].agg(["mean", "std"]).reindex(eps)
        m = grp["mean"].to_numpy()
        s = grp["std"].fillna(0).to_numpy()
        ax.plot(eps, m, label=f"{method.upper()} (n={sub.seed.nunique()} seeds)",
                color=INTEGRATOR_COLORS.get(method, "#444"), linewidth=2.0)
        ax.fill_between(eps, m - s, m + s, alpha=0.2, color=INTEGRATOR_COLORS.get(method, "#444"))

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.set_title("(a) Learning curves (energy reward)\n" + SUBTITLE)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.3)

    # Panel (b): final-window angle variance
    ax = axes[1]
    window = 50
    finals = (df.sort_values("episode")
                .groupby(["seed", "integrator"])
                .tail(window)
                .groupby("integrator")["angle_variance"]
                .agg(["mean", "std"]))
    bars = ax.bar(finals.index, finals["mean"],
                  yerr=finals["std"], capsize=6,
                  color=[INTEGRATOR_COLORS.get(m, "#444") for m in finals.index],
                  edgecolor="black")
    ax.set_ylabel(f"Angle variance (final {window} episodes, mean ± std)")
    ax.set_title(f"(b) Final angle variance\n{SUBTITLE}")
    ax.grid(axis="y", alpha=0.3)
    # Numerical labels above bars
    for bar, mu in zip(bars, finals["mean"]):
        ax.text(bar.get_x() + bar.get_width() / 2, mu, f"{mu:.3f}",
                ha="center", va="bottom", fontsize=9)

    # Ratio annotation in the title
    if set(finals.index) >= {"euler", "rk4"}:
        ratio = finals.loc["euler", "mean"] / max(finals.loc["rk4", "mean"], 1e-12)
        fig.suptitle(f"Euler vs RK4 — Euler has {ratio:.0f}× higher variance",
                     fontsize=12, fontweight="bold", y=1.02)

    fig.tight_layout()
    out = FIG_DIR / "integrator_comparison.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out.name}")


# ---------------------------------------------------------------------------
# Figure 2 — Algorithm comparison bar chart (PPO vs SAC vs LQR)
# ---------------------------------------------------------------------------
def figure_algorithm_comparison(data: dict[str, pd.DataFrame]) -> None:
    ppo = data.get("ppo")
    sac = data.get("sac")
    lqr = data.get("lqr")
    if ppo is None and sac is None and lqr is None:
        return

    # Use last 50 episodes per (seed, reward_type) as the "final" metric
    window = 50

    # NOTE: LQR reward_type was already normalised to "baseline" by _load_all().

    ALGO_COLORS = {"PPO": "#1f77b4", "SAC": "#2ca02c", "LQR": "#444444"}

    def finals(df: pd.DataFrame, algo_name: str) -> pd.DataFrame:
        if df is None:
            return pd.DataFrame()
        last = df.sort_values("episode").groupby(["seed", "reward_type"]).tail(window)
        agg = (last.groupby("reward_type")
                  .agg(mean_var=("angle_variance", "mean"),
                       std_var=("angle_variance", "std"),
                       mean_lsr=("lyapunov_satisfaction_rate", "mean"),
                       std_lsr=("lyapunov_satisfaction_rate", "std"))
                  .reset_index())
        agg["algorithm"] = algo_name
        return agg

    summary = pd.concat([finals(ppo, "PPO"),
                          finals(sac, "SAC"),
                          finals(lqr, "LQR")], ignore_index=True, sort=False)
    summary = summary.dropna(subset=["mean_var", "mean_lsr"])

    # Reward types that appear in at least 2 algorithms
    rt_counts = summary.groupby("reward_type")["algorithm"].nunique()
    common_rt = rt_counts[rt_counts >= 2].index.tolist()
    summary = summary[summary["reward_type"].isin(common_rt)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, metric, ylabel in zip(axes, ["mean_var", "mean_lsr"],
                                   ["Angle variance (lower = better)",
                                    "Lyapunov satisfaction rate (higher = better)"]):
        reward_types = sorted(summary["reward_type"].unique())
        algos = ["PPO", "SAC", "LQR"]
        x = np.arange(len(reward_types))
        width = 0.27
        for i, algo in enumerate(algos):
            vals, errs = [], []
            for rt in reward_types:
                row = summary[(summary["algorithm"] == algo) & (summary["reward_type"] == rt)]
                if row.empty:
                    vals.append(np.nan)
                    errs.append(0.0)
                else:
                    vals.append(row.iloc[0][metric])
                    errs.append(row.iloc[0][f"std_{metric.split('_')[1]}"] if metric.startswith("mean_var") else row.iloc[0]["std_lsr"])
            bars = ax.bar(x + (i - 1) * width, vals, width,
                          yerr=errs, capsize=4,
                          label=algo, hatch="//" if algo == "LQR" else None,
                          color=ALGO_COLORS[algo],
                          edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels(reward_types, rotation=15)
        ax.set_xlabel("Reward shaping condition")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel.split(' (')[0]}\n{SUBTITLE}")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=True, title="Algorithm")

    fig.suptitle("Algorithm comparison: PPO vs SAC vs LQR (final-window mean ± std)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "algorithm_comparison_barchart.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out.name}")


# ---------------------------------------------------------------------------
# Figure 3 — dV/dt distribution (LSR per-episode proxy)
# ---------------------------------------------------------------------------
def figure_dV_dt_distribution(data: dict[str, pd.DataFrame]) -> None:
    ppo = data.get("ppo")
    sac = data.get("sac")
    lqr = data.get("lqr")
    if ppo is None:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)

    # We treat each episode's LSR as one Bernoulli sample with probability
    # ~LSR of "dV/dt < 0". The per-episode LSR distribution visualises how
    # reliably each algorithm maintains Lyapunov descent.
    for ax, df, title in zip(axes,
                              [ppo, sac if sac is not None else ppo.head(0),
                               lqr if lqr is not None else ppo.head(0)],
                              ["PPO", "SAC", "LQR"]):
        if df is None or df.empty:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{title}\n{SUBTITLE}")
            continue

        reward_types = sorted(df["reward_type"].unique())
        samples = [df.loc[df["reward_type"] == rt, "lyapunov_satisfaction_rate"].to_numpy()
                   for rt in reward_types]

        parts = ax.violinplot(samples, showmeans=True, showmedians=False)
        for body, rt in zip(parts["bodies"], reward_types):
            body.set_facecolor(REWARD_COLORS.get(rt, "#888"))
            body.set_alpha(0.7)
            body.set_edgecolor("black")
        for partname in ("cbars", "cmins", "cmaxes", "cmeans"):
            if partname in parts:
                parts[partname].set_edgecolor("black")
                parts[partname].set_linewidth(1.0)

        ax.set_xticks(np.arange(1, len(reward_types) + 1))
        ax.set_xticklabels(reward_types, rotation=15)
        ax.set_ylabel("Lyapunov satisfaction rate (per episode)")
        ax.set_title(f"{title}\n{SUBTITLE}")
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, 1.05)
        # Annotate the mean LSR above each violin
        for i, s in enumerate(samples):
            ax.text(i + 1, max(1.02, np.mean(s) + 0.04),
                    f"μ={np.mean(s):.2f}", ha="center", fontsize=9)

    # Legend mapping color -> reward type
    legend_handles = [plt.Rectangle((0, 0), 1, 1,
                                    facecolor=REWARD_COLORS.get(rt, "#888"),
                                    alpha=0.7, edgecolor="black", label=rt)
                      for rt in sorted({rt for sub_df in [ppo, sac, lqr] if sub_df is not None for rt in sub_df["reward_type"].unique()})]
    fig.legend(handles=legend_handles, loc="lower center", ncol=min(8, len(legend_handles)),
               frameon=True, title="Reward type", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Per-episode LSR distribution (proxy for Lyapunov descent consistency)\n"
                 "Higher values = larger fraction of timesteps with dV/dt < 0 in that episode",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "dV_dt_distribution.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out.name}")


# ---------------------------------------------------------------------------
# Figure 4 — Push test recovery curve
# ---------------------------------------------------------------------------
def figure_push_test_recovery(data: dict[str, pd.DataFrame]) -> None:
    df = data.get("push_test")
    if df is None or df.empty:
        return

    fig, ax1 = plt.subplots(figsize=(8.5, 5.5))
    ax2 = ax1.twinx()

    push_mags = sorted(df["push_magnitude"].unique())
    reward_types = sorted(df["reward_type"].unique())
    for rt in reward_types:
        sub = df[df["reward_type"] == rt]
        grp = sub.groupby("push_magnitude").agg(
            mean_rec=("mean_recovery", "mean"),
            std_rec=("mean_recovery", "std"),
            mean_surv=("survival_rate", "mean"),
        ).reindex(push_mags)
        c = REWARD_COLORS.get(rt, "#888")
        ax1.plot(push_mags, grp["mean_rec"], "-o", color=c, linewidth=2,
                 label=f"{rt} (recovery)")
        ax1.fill_between(push_mags,
                          grp["mean_rec"] - grp["std_rec"].fillna(0),
                          grp["mean_rec"] + grp["std_rec"].fillna(0),
                          color=c, alpha=0.15)
        ax2.plot(push_mags, grp["mean_surv"], "--s", color=c, linewidth=1.5,
                 markersize=6, alpha=0.7, label=f"{rt} (survival)")

    ax1.set_xlabel("Push magnitude (rad/s impulse)")
    ax1.set_ylabel("Mean recovery timesteps (lower = more robust)", color="black")
    ax1.tick_params(axis="y", colors="black")
    ax2.set_ylabel("Survival rate", color="gray")
    ax2.tick_params(axis="y", colors="gray")
    ax1.set_title(f"Push-test robustness: recovery curve\n{SUBTITLE}")
    ax1.grid(alpha=0.3)
    # Single legend combining both axes
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=9)

    fig.tight_layout()
    out = FIG_DIR / "push_test_recovery_curve.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out.name}")


# ---------------------------------------------------------------------------
# Figure 5 — Reward-to-LSR training dynamics (dual axis)
# ---------------------------------------------------------------------------
def figure_reward_to_lsr_dynamics(data: dict[str, pd.DataFrame]) -> None:
    df = data.get("ppo")
    if df is None or df.empty:
        return
    if "energy" not in df["reward_type"].unique() or "sparse" not in df["reward_type"].unique():
        # Fallback: use whatever two reward types are available
        avail = sorted(df["reward_type"].unique())
        if len(avail) < 2:
            return
        rt_a, rt_b = avail[0], avail[1]
    else:
        rt_a, rt_b = "energy", "sparse"

    pair_df = df[df["reward_type"].isin([rt_a, rt_b])].copy()
    if pair_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    for ax, rt in zip(axes, [rt_a, rt_b]):
        sub_rt = pair_df[pair_df["reward_type"] == rt]
        ax_r = ax
        ax_l = ax.twinx()
        # Aggregate per episode across seeds
        grp = sub_rt.groupby("episode").agg(
            r_mean=("total_reward", "mean"),
            r_std=("total_reward", "std"),
            lsr_mean=("lyapunov_satisfaction_rate", "mean"),
            lsr_std=("lyapunov_satisfaction_rate", "std"),
        ).sort_index()
        ep = grp.index.to_numpy()
        rw  = _rolling_mean(grp["r_mean"].to_numpy(), window=20)
        lsr = _rolling_mean(grp["lsr_mean"].to_numpy(), window=20)

        c = REWARD_COLORS.get(rt, "#444")
        ax_l.plot(ep, rw, color=c, linewidth=2.2, label="Episode reward (rolling)")
        ax_l.fill_between(ep, _rolling_mean((grp["r_mean"] - grp["r_std"]).fillna(grp["r_mean"]).to_numpy(), 20),
                                  _rolling_mean((grp["r_mean"] + grp["r_std"]).fillna(grp["r_mean"]).to_numpy(), 20),
                          color=c, alpha=0.15)
        ax_r.plot(ep, lsr, color="black", linewidth=2.2, linestyle="--",
                  label="LSR (rolling)")
        ax_r.fill_between(ep, _rolling_mean((grp["lsr_mean"] - grp["lsr_std"]).fillna(grp["lsr_mean"]).to_numpy(), 20),
                                  _rolling_mean((grp["lsr_mean"] + grp["lsr_std"]).fillna(grp["lsr_mean"]).to_numpy(), 20),
                          color="black", alpha=0.10)

        ax_l.set_xlabel("Episode")
        ax_l.set_ylabel("Total reward", color=c)
        ax_l.tick_params(axis="y", colors=c)
        ax_r.set_ylabel("Lyapunov satisfaction rate", color="black")
        ax_r.tick_params(axis="y", colors="black")
        ax_l.set_title(f"{rt} reward\n{SUBTITLE}")
        ax_l.grid(alpha=0.3)
        h1, l1 = ax_l.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax_l.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, fontsize=9)

    fig.suptitle("Reward vs LSR training dynamics — testing the gradient-completeness coupling",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "reward_to_lsr_dynamics.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out.name}")


# ---------------------------------------------------------------------------
# Figure 6 — State space heatmap of V(θ₁, θ̇₁)
# ---------------------------------------------------------------------------
# The pendulum physics: V = KE + PE — replicates what metrics/lyapunov.py uses
# but restricted to the (theta1, theta1_dot) slice with all other state dims = 0.
def _pendulum_V(theta1_grid: np.ndarray, theta1dot_grid: np.ndarray,
                m: float = 1.0, g: float = 9.81, l: float = 1.0) -> np.ndarray:
    """Total energy on the (theta1, theta1_dot) plane (other joints pinned at 0).

    V = (1/2) m l^2 theta_dot^2 + m g l (1 - cos(theta))
    """
    KE = 0.5 * m * l ** 2 * theta1dot_grid ** 2
    PE = m * g * l * (1.0 - np.cos(theta1_grid))
    return KE + PE


def figure_state_space_heatmap() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    # Domain: theta1 in [-pi, pi], theta1_dot in [-4, 4] rad/s
    n = 200
    th1 = np.linspace(-np.pi, np.pi, n)
    th1d = np.linspace(-4.0, 4.0, n)
    TH1, TH1D = np.meshgrid(th1, th1d)
    V = _pendulum_V(TH1, TH1D)

    # Plot analytic V(x) — exactly what the LSR computation uses
    for ax, title in zip(axes, ["Analytic Lyapunov function V(θ₁, θ̇₁)",
                                "Smaller region (|θ₁|<1.0, |θ̇₁|<1.5)"]):
        if "Smaller" in title:
            mask = (np.abs(TH1) <= 1.0) & (np.abs(TH1D) <= 1.5)
            im = ax.imshow(np.where(mask, V, np.nan),
                           extent=[th1.min(), th1.max(), th1d.min(), th1d.max()],
                           origin="lower", aspect="auto",
                           cmap="viridis_r")
            ax.contour(TH1, TH1D, V, levels=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0],
                       colors="white", linewidths=0.8, alpha=0.6)
            # Overlay stable region
            ax.contour(TH1, TH1D, V, levels=[0.05, 0.2], colors="red", linewidths=1.4)
        else:
            im = ax.imshow(V, extent=[th1.min(), th1.max(), th1d.min(), th1d.max()],
                           origin="lower", aspect="auto", cmap="viridis_r")
            cs = ax.contour(TH1, TH1D, V, levels=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0],
                            colors="white", linewidths=0.9, alpha=0.7)
            ax.clabel(cs, inline=True, fontsize=8, fmt="V=%.2f")
        ax.plot(0, 0, marker="*", color="red", markersize=14,
                markeredgecolor="black", label="equilibrium (0,0)")
        ax.set_xlabel("θ₁ (rad)")
        ax.set_ylabel("θ̇₁ (rad/s)")
        ax.set_title(f"{title}\n{SUBTITLE}")
        ax.legend(loc="upper right", frameon=True, fontsize=9)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("V(θ₁, θ̇₁)")

    fig.suptitle("State space Lyapunov landscape — regions of attraction and energy contours",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "state_space_heatmap.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"Reading combined CSVs from: {COMBINED_DIR}")
    print(f"Writing figures to:        {FIG_DIR}")
    print()
    data = _load_all()
    print(f"Loaded: {sorted(data.keys())}")
    print()
    print("Generating figures...")
    figure_integrator_comparison(data)
    figure_algorithm_comparison(data)
    figure_dV_dt_distribution(data)
    figure_push_test_recovery(data)
    figure_reward_to_lsr_dynamics(data)
    figure_state_space_heatmap()
    print()
    print("Done.")


if __name__ == "__main__":
    main()
