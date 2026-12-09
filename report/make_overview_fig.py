"""生成实验报告系统架构流程图（红色高亮本人实现模块）。"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw_box(ax, x, y, w, h, tag, title, subtitle, shape_text, is_mine=False):
    if is_mine:
        edge = "#C81C18"
        face = "#FFF5F5"
        tag_bg = "#C81C18"
        title_color = "#991B1B"
        sub_color = "#7F1D1D"
        lw = 1.75
    else:
        edge = "#64748B"
        face = "#F1F5F9"
        tag_bg = "#475569"
        title_color = "#1E293B"
        sub_color = "#475569"
        lw = 1.25

    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.010,rounding_size=0.016",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(box)

    # 左上角小标签胶囊
    tag_w = max(0.056, len(tag) * 0.0074)
    tag_box = FancyBboxPatch(
        (x + 0.008, y + h - 0.042),
        tag_w,
        0.031,
        boxstyle="round,pad=0.003,rounding_size=0.007",
        facecolor=tag_bg,
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(tag_box)
    ax.text(
        x + 0.008 + tag_w / 2,
        y + h - 0.0265,
        tag,
        color="white",
        fontsize=7.2,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )

    # 标题
    ax.text(
        x + 0.014 + tag_w,
        y + h - 0.0265,
        title,
        color=title_color,
        fontsize=8.3,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )

    # 右上角规格标签
    if shape_text:
        ax.text(
            x + w - 0.008,
            y + h - 0.0265,
            shape_text,
            color=edge,
            fontsize=6.9,
            ha="right",
            va="center",
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": edge, "linewidth": 0.65},
            zorder=4,
        )

    # 说明正文
    ax.text(
        x + 0.010,
        y + 0.014,
        subtitle,
        color=sub_color,
        fontsize=7.4,
        ha="left",
        va="bottom",
        linespacing=1.32,
        zorder=4,
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#64748B", style="-|>"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": style, "color": color, "lw": 1.45, "mutation_scale": 10.5},
        zorder=5,
    )


def main():
    fig, ax = plt.subplots(figsize=(14.0, 5.5), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 顶栏标题与图例（充分留白避免重叠）
    ax.text(
        0.012,
        0.955,
        "Project 2: Classifier Visualization Pipeline",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="center",
    )

    # 红框图例（本人工作）
    leg_mine = FancyBboxPatch(
        (0.455, 0.928), 0.290, 0.052,
        boxstyle="round,pad=0.005,rounding_size=0.011",
        facecolor="#FFF5F5", edgecolor="#C81C18", linewidth=1.7,
    )
    ax.add_patch(leg_mine)
    ax.text(0.600, 0.954, "Implemented by Student (tasks.py & Task #4)",
            color="#B91C1C", fontsize=8.3, fontweight="bold", ha="center", va="center")

    # 蓝灰框图例（已有脚手架）
    leg_prov = FancyBboxPatch(
        (0.760, 0.928), 0.228, 0.052,
        boxstyle="round,pad=0.005,rounding_size=0.011",
        facecolor="#F1F5F9", edgecolor="#64748B", linewidth=1.25,
    )
    ax.add_patch(leg_prov)
    ax.text(0.874, 0.954, "Provided Starter (main.py & data/)",
            color="#334155", fontsize=8.3, fontweight="bold", ha="center", va="center")

    # 三个列容器
    cols = [
        (0.012, 0.312, "(a) Task #1: 2D Multi-Class Comparison"),
        (0.344, 0.312, "(b) Tasks #2 & #3: 3D Binary Geometry"),
        (0.676, 0.312, "(c) Task #4: Explained Extensions"),
    ]
    for cx, cw, ctitle in cols:
        panel = FancyBboxPatch(
            (cx, 0.024), cw, 0.876,
            boxstyle="round,pad=0.005,rounding_size=0.015",
            facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.0, zorder=1,
        )
        ax.add_patch(panel)
        ax.text(cx + 0.012, 0.872, ctitle, fontsize=9.4, fontweight="bold", color="#0F172A", ha="left", va="center")

    # ---------------- Column A: Task #1 ----------------
    ax_x, bw = 0.024, 0.288
    draw_box(
        ax, ax_x, 0.705, bw, 0.130,
        "Provided", "Iris 2D Split & Scaler",
        "Features: petal length x3, width x4 (cm)\n105 train / 45 val (stratified) + StandardScaler",
        "[150,2]", is_mine=False,
    )
    draw_box(
        ax, ax_x, 0.515, bw, 0.130,
        "Provided", "Fit & Query Models",
        "LogisticRegression & RandomForest (100 trees)\nEvaluate 160x120 = 19,200 scaled grid probes",
        "[120,160,3]", is_mine=False,
    )
    draw_box(
        ax, ax_x, 0.280, bw, 0.165,
        "TODO A", "plot_regions()",
        "Filled decision regions + class contours\n+ observed flower scatter & unit labels\nOut: logistic_regions / forest_regions.png",
        "2 figs", is_mine=True,
    )
    draw_box(
        ax, ax_x, 0.055, bw, 0.165,
        "TODO B", "plot_probabilities()",
        "3 species panels aligned via model.classes_\nShared 0–1 colorbar + P=0.5 contour lines\nOut: logistic_ / forest_probabilities.png",
        "2 figs", is_mine=True,
    )
    draw_arrow(ax, ax_x + bw / 2, 0.705, ax_x + bw / 2, 0.648, "#64748B")
    draw_arrow(ax, ax_x + bw / 2, 0.515, ax_x + bw / 2, 0.448, "#C81C18")
    draw_arrow(ax, ax_x + bw / 2, 0.280, ax_x + bw / 2, 0.223, "#C81C18")

    # ---------------- Column B: Tasks #2 & #3 ----------------
    bx_x = 0.356
    draw_box(
        ax, bx_x, 0.705, bw, 0.130,
        "Provided", "Binary Iris 3D Subset",
        "Filter versicolor (1) & virginica (2) only\nRaw cm: [x2 sepal W, x3 petal L, x4 petal W]",
        "[100,3]", is_mine=False,
    )
    draw_box(
        ax, bx_x, 0.515, bw, 0.130,
        "Provided", "3D Logistic Model",
        "Fit on all 100 binary flowers (raw cm)\nclasses_ = [1, 2], coef w=[w2,w3,w4], bias b",
        "s=w·x+b", is_mine=False,
    )
    draw_box(
        ax, bx_x, 0.280, bw, 0.165,
        "TODO C", "plot_boundary_3d()",
        "Solve x4 = -(w2*x2 + w3*x3 + b)/w4 (s=0)\nClip to data box + 3D observed flower scatter\nOut: outputs/boundary_3d.png",
        "Task #2", is_mine=True,
    )
    draw_box(
        ax, bx_x, 0.055, bw, 0.165,
        "TODO D", "plot_probability_3d()",
        "11x15x11 = 1,815 3D probes, col via classes_\nFixed 0–1 colorbar + outlined flowers\nOut: outputs/probability_3d.png",
        "Task #3", is_mine=True,
    )
    draw_arrow(ax, bx_x + bw / 2, 0.705, bx_x + bw / 2, 0.648, "#64748B")
    draw_arrow(ax, bx_x + bw / 2, 0.515, bx_x + bw / 2, 0.448, "#C81C18")
    draw_arrow(ax, bx_x + bw / 2, 0.280, bx_x + bw / 2, 0.223, "#C81C18")

    # ---------------- Column C: Task #4 ----------------
    cx_x = 0.688
    draw_box(
        ax, cx_x, 0.705, bw, 0.130,
        "Provided", "Saved Model States",
        "learning_states.npz: W (301,2,3), b (301,3)\nlearning_history.csv: 301 accuracy records",
        "301 ep", is_mine=False,
    )
    draw_box(
        ax, cx_x, 0.495, bw, 0.155,
        "Hook", "draw_frame(W, b)",
        "Forward score = scaled_grid @ W + b (no refit)\nRender decision boundaries for any saved epoch\nShared by snapshot panels & GIF animation",
        "tasks.py", is_mine=True,
    )
    draw_box(
        ax, cx_x, 0.280, bw, 0.160,
        "Ext B", "Replay & Acc Curve",
        "Epochs 0 / 15 / 300 snapshots + full curve\nOut: outputs/learning_replay.png\n     outputs/learning_replay.gif (47 frames)",
        "Task #4B", is_mine=True,
    )
    draw_box(
        ax, cx_x, 0.055, bw, 0.165,
        "Ext A", "3D Overlay & Slices",
        "Reuse 3D binary model from Panel (b)\nCombine P=0.5 plane + 1,815 probes + 3 slices\nat x4 = 1.2 / 1.8 / 2.4 cm -> overlay_3d.png",
        "Task #4A", is_mine=True,
    )
    draw_arrow(ax, cx_x + bw / 2, 0.705, cx_x + bw / 2, 0.653, "#C81C18")
    draw_arrow(ax, cx_x + bw / 2, 0.495, cx_x + bw / 2, 0.443, "#C81C18")

    # 从 Panel (b) 的 3D 概率/模型连一条清晰红色虚线箭头到 Ext A
    ax.annotate(
        "",
        xy=(cx_x - 0.002, 0.138),
        xytext=(bx_x + bw + 0.002, 0.138),
        arrowprops={"arrowstyle": "-|>", "color": "#C81C18", "lw": 1.45, "ls": "--", "mutation_scale": 10.5},
        zorder=5,
    )

    out_path = Path(__file__).resolve().parent / "figs" / "pipeline_overview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print("SAVED", out_path)


if __name__ == "__main__":
    main()
