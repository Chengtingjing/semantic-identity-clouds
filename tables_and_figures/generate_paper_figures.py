#!/usr/bin/env python3
"""Reproduce Paper Figures 1, 2, and 3 from aggregated CSV tables."""
from __future__ import annotations

import csv
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
CSV_DIR = HERE / "csv"
OUT_DIR = HERE / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8,
    "axes.linewidth": 0.75,
})

COLORS = {
    "teal": "#0F6B72",
    "teal_light": "#E7F3F4",
    "clay": "#A84A28",
    "clay_light": "#FBF0EB",
    "slate": "#4B5563",
    "slate_light": "#F3F5F7",
    "gold": "#C58B14",
    "gold_light": "#FDF6E7",
    "border": "#2D3748",
    "grid": "#E2E8F0",
}


def save_fig(fig, name: str) -> None:
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.png", bbox_inches="tight", dpi=180)
    plt.close(fig)


def draw_box(ax, xy, w, h, title, subtitle="", fc="#FFFFFF", ec="#2D3748", lw=0.9, title_size=7.6, sub_size=6.5, title_color="#1A202C"):
    patch = FancyBboxPatch(
        xy, w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(patch)
    cx = xy[0] + w / 2.0
    if subtitle:
        ax.text(cx, xy[1] + h * 0.64, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color)
        ax.text(cx, xy[1] + h * 0.29, subtitle, ha="center", va="center", fontsize=sub_size, color="#374151")
    else:
        ax.text(cx, xy[1] + h * 0.5, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color)


def draw_arrow(ax, p1, p2, color="#2D3748", rad=0.0, lw=0.9, ls="-"):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=9,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=f"arc3,rad={rad}",
    ))


def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(8.6, 2.35))
    ax.set_xlim(-0.015, 1.015)
    ax.set_ylim(-0.03, 1.03)
    ax.axis("off")

    ax.text(0.20, 0.96, "(a) Recommender & Cloud Coordinate Map", ha="center", fontsize=8.2, fontweight="bold", color="#1A202C")
    ax.text(0.585, 0.96, "(b) Retrieval Paths & Join", ha="center", fontsize=8.2, fontweight="bold", color="#1A202C")
    ax.text(0.875, 0.96, "(c) Cloud-Claim Ladder", ha="center", fontsize=8.2, fontweight="bold", color="#1A202C")

    draw_box(ax, (0.00, 0.54), 0.18, 0.28, r"User History $s_u$", "Frozen sequence encoder", fc=COLORS["slate_light"], title_size=7.8, sub_size=6.7)
    draw_box(ax, (0.00, 0.10), 0.18, 0.29, r"Catalog Item $i \in \mathcal{I}$", r"Base ID $z_i^{(0)}$ + train prefixes", fc=COLORS["slate_light"], title_size=7.8, sub_size=6.7)
    draw_box(ax, (0.22, 0.54), 0.19, 0.28, r"Identity Cloud $C_i$", r"$m_i$ distinct valid codes ($\leq M$)", fc=COLORS["teal_light"], ec=COLORS["teal"], lw=1.15, title_size=7.8, sub_size=6.7, title_color=COLORS["teal"])
    draw_box(ax, (0.22, 0.10), 0.19, 0.29, "Matched Allocations", "Transition vs. Ctx / Global /\nSupport / Geometry controls", fc=COLORS["clay_light"], ec=COLORS["clay"], lw=1.05, title_size=7.6, sub_size=6.4, title_color=COLORS["clay"])

    draw_arrow(ax, (0.192, 0.68), (0.208, 0.68))
    draw_arrow(ax, (0.192, 0.245), (0.208, 0.245))
    draw_arrow(ax, (0.315, 0.405), (0.315, 0.525), color=COLORS["clay"])

    draw_box(ax, (0.45, 0.54), 0.155, 0.28, r"Score Path ($\Delta_{\mathrm{score}}$)", "Masked max / pen-max /\nLSE / mean / gate", fc="#FFFFFF", title_size=7.5, sub_size=6.4)
    draw_box(ax, (0.45, 0.10), 0.155, 0.29, r"Graph Path ($\Delta_{\mathrm{graph}}$)", "Pairwise max token sim.\nfixed degree budget $D$", fc="#FFFFFF", title_size=7.5, sub_size=6.4)
    draw_box(ax, (0.64, 0.32), 0.098, 0.30, "Catalog Join", "Deduplicate\nto top-K items", fc=COLORS["slate_light"], title_size=7.3, sub_size=6.2)

    draw_arrow(ax, (0.422, 0.68), (0.438, 0.68), color=COLORS["teal"])
    draw_arrow(ax, (0.422, 0.61), (0.438, 0.27), color=COLORS["teal"], rad=0.10)
    draw_arrow(ax, (0.617, 0.66), (0.630, 0.53))
    draw_arrow(ax, (0.617, 0.26), (0.630, 0.41))

    rungs = [
        ("1. Cloud-Interface Gain", r"$\Delta_{\mathrm{cloud}}(p) > 0$ vs. static", COLORS["teal_light"], COLORS["teal"]),
        ("2. Provenance & Path", r"Graph co-occur & $\Delta_{\mathrm{score}}, \Delta_{\mathrm{graph}}$", "#FFFFFF", COLORS["slate"]),
        ("3. Policy Attribution", r"$\Delta_{\mathrm{policy}}(p) > 0$ vs. controls", COLORS["clay_light"], COLORS["clay"]),
        ("4. Support & Coverage", "Tail/head strata & Cov@10", COLORS["gold_light"], COLORS["gold"]),
        ("5. Cross-Model & Joint", "TIGER, LETTER, joint PQ, cost", "#FFFFFF", COLORS["slate"]),
    ]
    y0 = 0.725
    for idx, (rt, rs, rfc, rec) in enumerate(rungs):
        yy = y0 - idx * 0.165
        draw_box(ax, (0.77, yy), 0.23, 0.125, rt, rs, fc=rfc, ec=rec, lw=0.9, title_size=7.0, sub_size=6.1, title_color="#1A202C")
    draw_arrow(ax, (0.747, 0.47), (0.758, 0.47))

    save_fig(fig, "fig1_framework_overview")


def make_fig2() -> None:
    cats = ["Beauty", "Toys", "Sports", "CDs"]
    ndcg_full = [(0.40, -3.93, 4.73), (1.27, -5.45, 7.97), (2.41, -1.51, 6.55), (5.26, 1.18, 9.59)]
    ndcg_score = [(0.71, -2.73, 4.34), (0.25, -4.74, 5.28), (2.46, -0.78, 5.90), (0.21, -1.36, 1.75)]
    rec_full = [(3.58, -6.26, 13.86), (4.64, -9.79, 19.58), (3.37, -5.62, 12.64), (11.83, 4.25, 19.67)]
    rec_score = [(1.79, -7.15, 10.73), (1.55, -9.27, 12.88), (3.93, -3.37, 11.52), (1.20, -2.39, 4.92)]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.15), sharey=True)
    y_base = np.arange(len(cats))[::-1]
    dy = 0.16
    panels = [
        (axes[0], ndcg_full, ndcg_score, r"$\Delta$NDCG@10 ($\times 10^{-4}$)", (-6.5, 11.2)),
        (axes[1], rec_full, rec_score, r"$\Delta$Recall@10 ($\times 10^{-4}$)", (-11.5, 22.0)),
    ]
    for ax, d_full, d_score, xlabel, xlim in panels:
        ax.axvline(0.0, color="#374151", linewidth=0.95, linestyle="--", zorder=1)
        ax.grid(axis="x", color=COLORS["grid"], linewidth=0.6, zorder=0)
        for i, y in enumerate(y_base):
            pf, lof, hif = d_full[i]
            ps, los, his = d_score[i]
            is_sep = lof > 0
            ax.plot([lof, hif], [y + dy, y + dy], color=COLORS["teal"], linewidth=1.5, zorder=3)
            ax.plot([lof, lof], [y + dy - 0.055, y + dy + 0.055], color=COLORS["teal"], linewidth=1.2, zorder=3)
            ax.plot([hif, hif], [y + dy - 0.055, y + dy + 0.055], color=COLORS["teal"], linewidth=1.2, zorder=3)
            ax.scatter([pf], [y + dy], color=COLORS["teal"], s=28, marker="o", zorder=4)
            if is_sep:
                ax.text(hif + (xlim[1] - xlim[0]) * 0.02, y + dy, f"+{pf:.2f}*", va="center", ha="left", fontsize=7.0, fontweight="bold", color=COLORS["teal"])
            ax.plot([los, his], [y - dy, y - dy], color=COLORS["clay"], linewidth=1.4, zorder=3)
            ax.plot([los, los], [y - dy - 0.055, y - dy + 0.055], color=COLORS["clay"], linewidth=1.1, zorder=3)
            ax.plot([his, his], [y - dy - 0.055, y - dy + 0.055], color=COLORS["clay"], linewidth=1.1, zorder=3)
            ax.scatter([ps], [y - dy], color=COLORS["clay"], s=26, marker="s", zorder=4)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y_base)
    axes[0].set_yticklabels(cats, fontsize=8, fontweight="bold")
    legend_handles = [
        Line2D([0], [0], color=COLORS["teal"], marker="o", linewidth=1.4, markersize=5, label="Full cloud (graph + score)"),
        Line2D([0], [0], color=COLORS["clay"], marker="s", linewidth=1.4, markersize=5, label="Score-only (static graph)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=2, frameon=False, fontsize=7.8, bbox_to_anchor=(0.52, 1.04))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.22, top=0.84, wspace=0.12)
    save_fig(fig, "fig2_geometry_matched_forest")


def make_fig3() -> None:
    with (CSV_DIR / "e08_156_runs.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    statics = {
        (row["category"], float(row["beam_scale"])): (float(row["ndcg@10"]), float(row["recall@10"]))
        for row in rows if row["policy"] in ("shared", "static")
    }
    cats = [("Beauty", "Beauty"), ("Toys_and_Games", "Toys"), ("Sports_and_Outdoors", "Sports"), ("CDs_and_Vinyl", "CDs")]
    budgets = [0.5, 1.0, 2.0]
    b_labels = ["0.5x", "1x (native)", "2x"]

    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.05), sharey=False)
    x = np.arange(len(budgets))
    w = 0.25
    for idx, (c_raw, c_disp) in enumerate(cats):
        ax = axes[idx]
        s_vals, g_vals, f_vals = [], [], []
        for b in budgets:
            _, sr = statics[(c_raw, b)]
            for p_name, lst in [("score_only", s_vals), ("graph_only", g_vals), ("full", f_vals)]:
                match = [r for r in rows if r["category"] == c_raw and float(r["beam_scale"]) == b and r["policy"] == "transition" and r["path"] == p_name][0]
                lst.append((float(match["recall@10"]) - sr) * 1e4)
        ax.axhline(0.0, color="#374151", linewidth=0.7)
        ax.grid(axis="y", color=COLORS["grid"], linewidth=0.55, zorder=0)
        ax.bar(x - w, s_vals, width=w, color=COLORS["clay"], edgecolor="#1A202C", linewidth=0.45, label="Score-only", zorder=3)
        ax.bar(x, g_vals, width=w, color="#8FB9AA", edgecolor="#1A202C", linewidth=0.45, label="Graph-only", zorder=3)
        ax.bar(x + w, f_vals, width=w, color=COLORS["teal"], edgecolor="#1A202C", linewidth=0.45, label="Full cloud", zorder=3)
        ax.set_title(c_disp, fontsize=8.2, fontweight="bold", pad=4)
        ax.set_xticks(x)
        ax.set_xticklabels(b_labels, fontsize=7.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel(r"$\Delta$Recall@10 ($\times 10^{-4}$)", fontsize=7.8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7.8, bbox_to_anchor=(0.52, 1.05))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.18, top=0.81, wspace=0.26)
    save_fig(fig, "fig3_path_beam_decomposition")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print(f"Generated fig1, fig2, and fig3 in {OUT_DIR}")
