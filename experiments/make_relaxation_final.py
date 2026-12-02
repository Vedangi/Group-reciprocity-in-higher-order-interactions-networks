#!/usr/bin/env python3
"""Relaxation figure from the FINAL beta=0 chains (phase A, 1000 sweeps):
one chain started at the observed multihypergraph and one
at an independent random realization of the same projection.
"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) 

REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
DEFAULT_TRACE_ROOT = os.path.join(REPO_ROOT, "results", "traces")
DEFAULT_SUMMARY = os.path.join(
    REPO_ROOT, "results", "summaries", "summary_s1000.csv"         )
DEFAULT_FIGURE_ROOT = os.path.join(REPO_ROOT, "results", "figures")
from make_main_outputs import INK, BODY, MUTED, GRID, SURF  # noqa: E402

ORDER = [("emaileu", "Email-Eu"), ("enron", "Enron"), ("dnc", "DNC"), ("fauci", "Fauci"),
         ("radoslaw", "Radoslaw"), ("twitter", "Twitter (Congress)"), ("congress", "Congress-bills")]
C_REAL, C_FILL = "#2a78d6", "#eb6834"
MEAS = {"multi": ("r2_multi", "beta+0.0", "k3-25", r"$\mathcal{R}^{\rm m}_{\rm part}$"),
        "support": ("r2_support_M", "beta+0.0_dedup", "k3-25-dedup", r"$\mathcal{R}_{\rm part}$ (support)")}


def style(ax):
    ax.set_facecolor(SURF)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.9)
    ax.grid(False)
    ax.tick_params(labelsize=8.5, colors=INK, length=3, width=0.8)


def main():
    p = argparse.ArgumentParser()
    # p.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "final"))*
    p.add_argument("--set", choices=list(MEAS), default="multi")
    # p.add_argument("--summary", default="summary_s1000.csv") *
    p.add_argument("--traces", default=DEFAULT_TRACE_ROOT)
    p.add_argument("--summary", default=DEFAULT_SUMMARY)
    p.add_argument("--figure-dir", default=DEFAULT_FIGURE_ROOT)
    p.add_argument("--max-sweeps", type=int, default=1000)
    p.add_argument("--datasets", nargs="*", default=None,
                   help="subset (keys) -> single row of panels, legend below; "
                        "default: all seven in a 2 x 4 grid")
    a = p.parse_args()
    order = [(k, n) for k, n in ORDER if a.datasets is None or k in a.datasets]
    one_row = a.datasets is not None
    # root = os.path.abspath(a.out) *
    # col, tag, filt, ylab = MEAS[a.set]
    # S = pd.read_csv(os.path.join(root, a.summary))*
         
    trace_root = os.path.abspath(a.traces)
    figure_dir = os.path.abspath(a.figure_dir)
    os.makedirs(figure_dir, exist_ok=True)
    col, tag, filt, ylab = MEAS[a.set]
    S = pd.read_csv(os.path.abspath(a.summary))
    S = S[(S.beta == 0) & (S["filter"] == filt) & (S.measure == col) &
          ~S.combo.str.contains("indep")].set_index("dataset")

    if one_row:
        fig, axes = plt.subplots(1, len(order), figsize=(2.9 * len(order), 3.3), squeeze=False)
    else:
        fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.0))
    fig.patch.set_facecolor(SURF)
    for ax, (key, name) in zip(axes.flat, order):
        style(ax)
        mu, sd = S.loc[key, "null_mean"], S.loc[key, "null_sd"]
        ax.axhspan(mu - 2 * sd, mu + 2 * sd, color=GRID, alpha=0.6, lw=0, zorder=1)
        for chain, c in (("chain0_observed", C_REAL), ("chain1_fill", C_FILL)):
            # tr = pd.read_csv(os.path.join(root, key, tag, chain, "trace.csv")) *
            tr = pd.read_csv(os.path.join(trace_root, key, tag, chain, "trace.csv"))
            tr = tr[tr.sweep <= a.max_sweeps]
            ax.plot(tr.sweep, tr[col], color=c, lw=1.4, zorder=2)
        ax.set_xscale("symlog", linthresh=2)
        ax.set_xlim(0, a.max_sweeps)
        ticks = [0, 2, 10, 100, 1000] if a.max_sweeps >= 1000 else [0, 2, 10, 100]
        ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
        ax.set_title(name, fontsize=10, color=INK, pad=4)
        obs = S.loc[key, "observed"]
        ax.text(0.98, 0.97, f"observed {obs:.3f}\nnull {mu:.4f}", transform=ax.transAxes,
                fontsize=7.5, color=INK, ha="right", va="top")
    handles = [Line2D([], [], color=C_REAL, lw=2, label="start: observed hypergraph"),
               Line2D([], [], color=C_FILL, lw=2, label="start: random realization of the projection"),
               plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.6, label="null mean ± 2 sd (all retained states)")]
    if one_row:
        for ax in axes.flat:
            ax.set_xlabel("sweep (symlog)", fontsize=9, color=INK)
        axes[0, 0].set_ylabel(ylab, fontsize=10, color=INK)
        fig.legend(handles=handles, fontsize=9, frameon=False, labelcolor=INK, ncol=3,
                   loc="lower center", bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    else:
        axes.flat[-1].axis("off")
        axes.flat[-1].legend(handles=handles, fontsize=8.5, frameon=False, labelcolor=INK,
                             loc="center left")
        for ax in axes[1, :3]:
            ax.set_xlabel("sweep (symlog)", fontsize=9, color=INK)
        axes[0, 3].set_xlabel("sweep (symlog)", fontsize=9, color=INK)
        for ax in axes[:, 0]:
            ax.set_ylabel(ylab, fontsize=10, color=INK)
        fig.tight_layout()
    stem = (f"fig_relaxation{'_support' if a.set == 'support' else ''}"
            + ("_row" if one_row else ""))
    for ext in ("pdf", "png"):
        # out = os.path.join(root, f"{stem}.{ext}") *
        out = os.path.join(figure_dir, f"{stem}.{ext}")
        fig.savefig(out, facecolor=SURF, dpi=180)
        print("[saved]", out)


if __name__ == "__main__":
    main()

# Usage:
#   <venv-python> make_relaxation_final.py                # multi, chain0_observed vs chain1_fill
#   <venv-python> make_relaxation_final.py --set support  # dedup-start chains (phase D)

