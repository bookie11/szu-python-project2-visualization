"""Project 2 分类器可视化核心绘图模块。

本模块将绘图逻辑与模型训练解耦，提供以下函数：
- Task #1: plot_regions, plot_probabilities
- Task #2: plot_boundary_3d
- Task #3: plot_probability_3d
- Task #4: draw_frame（以及扩展视图辅助函数）
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# 统一的三分类配色方案（蓝 / 橙 / 绿，兼顾色觉障碍可读性与黑白打印对比度）
SPECIES_NAMES = ("setosa", "versicolor", "virginica")
POINT_COLORS = ("#1D67C8", "#D55E00", "#009E73")
REGION_COLORS = ("#CBDFFF", "#FFE2C7", "#C6E5DC")
PASTEL_CMAP = ListedColormap(REGION_COLORS)
CLASS_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], len(REGION_COLORS))
BOUNDARY_INK = "#1F2933"


# Task #1, slides 43–46 — 2D 决策区域图
def plot_regions(ax, xx, yy, region, X, y):
    """在二维特征平面 (x3, x4) 上绘制分类器决策区域并叠加实测样本。

    参数
    ----
    ax : matplotlib.axes.Axes
        目标二维坐标轴。
    xx, yy : ndarray, shape (H, W)
        由 np.meshgrid 生成的花瓣长度 x3 与花瓣宽度 x4 网格（单位：cm）。
    region : ndarray, shape (H, W)
        每个探测网格点的预测类别 ID（0, 1, 2）。
    X : ndarray, shape (N, 2)
        观测花朵的原始特征 [petal length, petal width]（单位：cm）。
    y : ndarray, shape (N,)
        观测花朵的真实类别标签（0, 1, 2）。
    """
    # 1. 使用离散等级填充预测类别区域，再叠加等高线标出类别分界
    ax.contourf(
        xx,
        yy,
        region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=PASTEL_CMAP,
        norm=CLASS_NORM,
        alpha=0.92,
        zorder=1,
    )
    ax.contour(
        xx,
        yy,
        region,
        levels=[0.5, 1.5],
        colors=BOUNDARY_INK,
        linewidths=1.25,
        zorder=2,
    )

    # 2. 按物种逐类叠加实测样本点，白色细描边便于与浅色背景区分
    for class_id, name in enumerate(SPECIES_NAMES):
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            color=POINT_COLORS[class_id],
            s=40,
            edgecolors="white",
            linewidths=0.75,
            label=f"{name} (n={int(mask.sum())})",
            zorder=3,
        )

    # 3. 统一坐标范围、特征名称与物理单位
    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))
    ax.set_xlabel("Petal length $x_3$ (cm)", fontsize=11)
    ax.set_ylabel("Petal width $x_4$ (cm)", fontsize=11)
    ax.set_title("2D Decision Regions & Observed Iris Flowers", fontsize=12, fontweight="bold")
    ax.grid(color="#64748B", alpha=0.18, linestyle="--", linewidth=0.6, zorder=0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=9.5, title="Observed species")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# Task #1, slides 47–49 — 各类别预测概率分布图
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """按物种分别绘制预测概率热力等高图，统一固定 0–1 色标。

    参数
    ----
    axes : Sequence[matplotlib.axes.Axes]
        长度为 3 的子图数组，每个子图对应一个物种。
    xx, yy : ndarray, shape (H, W)
        花瓣长度 x3 与花瓣宽度 x4 网格（单位：cm）。
    probabilities : ndarray, shape (H, W, C)
        网格点上各物种的预测概率，最后一维顺序与 class_names 一致。
    class_names : Sequence[str]
        与 probabilities 列顺序对齐的类别名称。
    """
    levels = np.linspace(0.0, 1.0, 11)
    contour_handle = None

    for idx, (ax, name) in enumerate(zip(axes, class_names)):
        prob_layer = probabilities[..., idx]
        contour_handle = ax.contourf(
            xx,
            yy,
            prob_layer,
            levels=levels,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        # 叠加 P = 0.5 虚线等值线，突出高置信区与不确定过渡带的界线
        if prob_layer.min() < 0.5 < prob_layer.max():
            ax.contour(
                xx,
                yy,
                prob_layer,
                levels=[0.5],
                colors="white",
                linewidths=1.2,
                linestyles="--",
            )

        ax.set_xlim(float(xx.min()), float(xx.max()))
        ax.set_ylim(float(yy.min()), float(yy.max()))
        ax.set_xlabel("Petal length $x_3$ (cm)", fontsize=10.5)
        if idx == 0:
            ax.set_ylabel("Petal width $x_4$ (cm)", fontsize=10.5)
        ax.set_title(f"P({name})", fontsize=11.5, fontweight="bold")
        ax.tick_params(labelsize=9.5)

    # 所有面板共享 0–1 刻度色条，确保跨物种可直接比较概率大小
    fig = axes[0].figure
    cbar = fig.colorbar(
        contour_handle,
        ax=axes,
        ticks=np.linspace(0.0, 1.0, 6),
        shrink=0.92,
        pad=0.02,
    )
    cbar.set_label("Predicted class probability (0–1)", fontsize=10.5)


# Task #2, slides 50–52 — 三维二分类决策平面
def plot_boundary_3d(ax, model, X, y):
    """在三维特征空间 (x2, x3, x4) 中绘制观测点与 P(virginica) = 0.5 决策平面。

    参数
    ----
    ax : mpl_toolkits.mplot3d.axes3d.Axes3D
        三维坐标轴。
    model : LogisticRegression
        在原始厘米单位下对 versicolor (1) 与 virginica (2) 拟合的二分类模型。
    X : ndarray, shape (100, 3)
        特征矩阵，三列依次为 [sepal width x2, petal length x3, petal width x4] (cm)。
    y : ndarray, shape (100,)
        真实类别标签（1 表示 versicolor，2 表示 virginica）。
    """
    # 读取模型参数：线性得分 s = w2*x2 + w3*x3 + w4*x4 + b = 0 即 P(virginica) = 0.5
    w2, w3, w4 = model.coef_[0]
    b = float(model.intercept_[0])

    # 1. 绘制两类实测样本点（versicolor 与 virginica）
    binary_style = [
        (1, "versicolor", POINT_COLORS[1], "o"),
        (2, "virginica", POINT_COLORS[2], "^"),
    ]
    for class_id, label_name, color, marker in binary_style:
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            color=color,
            marker=marker,
            s=42,
            edgecolors="white",
            linewidths=0.55,
            depthshade=True,
            label=f"{label_name} (n={int(mask.sum())})",
        )

    # 2. 在 (x2, x3) 网格上求解决策平面 x4 = -(w2*x2 + w3*x3 + b) / w4
    x2_min, x2_max = float(X[:, 0].min()) - 0.12, float(X[:, 0].max()) + 0.12
    x3_min, x3_max = float(X[:, 1].min()) - 0.15, float(X[:, 1].max()) + 0.15
    z_min, z_max = float(X[:, 2].min()) - 0.15, float(X[:, 2].max()) + 0.15

    x2_grid, x3_grid = np.meshgrid(
        np.linspace(x2_min, x2_max, 45),
        np.linspace(x3_min, x3_max, 45),
    )
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4

    # 将超出数据盒 z 轴范围的平面部分掩码掉，避免平面过度延伸压缩数据区域
    x4_visible = np.where((x4_grid >= z_min) & (x4_grid <= z_max), x4_grid, np.nan)
    ax.plot_surface(
        x2_grid,
        x3_grid,
        x4_visible,
        color="#64748B",
        alpha=0.36,
        edgecolor="#334155",
        linewidth=0.25,
        rstride=3,
        cstride=3,
        antialiased=True,
    )

    # 3. 坐标轴范围、单位、视角与图例
    ax.set_xlim(x2_min, x2_max)
    ax.set_ylim(x3_min, x3_max)
    ax.set_zlim(z_min, z_max)
    ax.set_xticks([2.0, 2.5, 3.0, 3.5])
    ax.set_xlabel("Sepal width $x_2$ (cm)", labelpad=8, fontsize=10.5)
    ax.set_ylabel("Petal length $x_3$ (cm)", labelpad=8, fontsize=10.5)
    ax.set_zlabel("Petal width $x_4$ (cm)", labelpad=8, fontsize=10.5)
    ax.set_title("3D Binary Decision Boundary: $P(\\mathrm{virginica}) = 0.5$", fontsize=12, fontweight="bold", pad=12)
    ax.view_init(elev=22, azim=-128)

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="#64748B", edgecolor="#334155", alpha=0.45))
    labels.append("Decision plane ($s = 0$)")
    ax.legend(handles, labels, loc="upper left", frameon=True, framealpha=0.92, fontsize=9.5)


# Task #3, slide 53 — 三维空间概率分布视图
def plot_probability_3d(ax, model, X, y):
    """在三维特征空间中采样探测网格并按 P(virginica) 着色。

    参数
    ----
    ax : mpl_toolkits.mplot3d.axes3d.Axes3D
        三维坐标轴。
    model : LogisticRegression
        二分类逻辑回归模型，其 classes_ 为 [1, 2] 对应 [versicolor, virginica]。
    X : ndarray, shape (100, 3)
        实测花朵三维特征 [x2, x3, x4]（单位：cm）。
    y : ndarray, shape (100,)
        真实类别标签（1 或 2）。
    """
    # 依据 model.classes_ 动态定位 virginica (类 ID = 2) 所在的概率列
    classes = list(model.classes_)
    virginica_col = classes.index(2)

    # 1. 构造 11 x 15 x 11 = 1815 个三维探测点（与讲义 P53 网格规模一致）
    x2_vals = np.linspace(float(X[:, 0].min()) - 0.1, float(X[:, 0].max()) + 0.1, 11)
    x3_vals = np.linspace(float(X[:, 1].min()) - 0.15, float(X[:, 1].max()) + 0.15, 15)
    x4_vals = np.linspace(float(X[:, 2].min()) - 0.1, float(X[:, 2].max()) + 0.1, 11)
    g2, g3, g4 = np.meshgrid(x2_vals, x3_vals, x4_vals, indexing="ij")
    probes = np.column_stack([g2.ravel(), g3.ravel(), g4.ravel()])

    # 2. 计算每个探测点的 P(virginica) 并绘制半透明三维概率体
    p_virginica = model.predict_proba(probes)[:, virginica_col]
    probe_scatter = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=p_virginica,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=15,
        alpha=0.32,
        edgecolors="none",
        depthshade=False,
    )

    # 3. 叠加描边实测样本点，方便对照观测样本所处的概率区间
    for class_id, name, marker, color in [
        (1, "Observed versicolor", "o", POINT_COLORS[1]),
        (2, "Observed virginica", "^", POINT_COLORS[2]),
    ]:
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            color=color,
            marker=marker,
            s=40,
            edgecolors="#111827",
            linewidths=0.75,
            depthshade=False,
            label=name,
        )

    ax.set_xlabel("Sepal width $x_2$ (cm)", labelpad=8, fontsize=10.5)
    ax.set_ylabel("Petal length $x_3$ (cm)", labelpad=8, fontsize=10.5)
    ax.set_zlabel("Petal width $x_4$ (cm)", labelpad=8, fontsize=10.5)
    ax.set_xticks([2.0, 2.5, 3.0, 3.5])
    ax.set_title("3D Probability Space: $P(\\mathrm{virginica} \\mid x_2, x_3, x_4)$", fontsize=12, fontweight="bold", pad=12)
    ax.view_init(elev=22, azim=-128)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=9)

    # 固定 0–1 概率刻度色条（保持色条不透明，避免低 alpha 散点导致色条发淡）
    cbar = ax.figure.colorbar(
        probe_scatter,
        ax=ax,
        shrink=0.72,
        pad=0.10,
        ticks=np.linspace(0.0, 1.0, 6),
    )
    cbar.solids.set(alpha=1.0)
    cbar.set_label("$P(\\mathrm{virginica})$ (fixed 0–1 scale)", fontsize=10)


# Task #4, slides 54–57 — 保存状态回放帧绘制钩子
def draw_frame(ax, state, grid, shape, X, y):
    """使用保存的模型参数 (W, b) 在固定网格上绘制某一训练轮次的决策区域（不重新训练）。

    参数
    ----
    ax : matplotlib.axes.Axes
        目标二维坐标轴。
    state : tuple[ndarray, ndarray] | dict
        既可直接传入 (W, b) 二元组（W 形状 (2, 3), b 形状 (3,)），
        也可传入包含 W、b 以及可选 epoch、train_acc、val_acc、xx、yy 的字典。
    grid : ndarray, shape (H*W, 2)
        已经过训练集 StandardScaler 标准化后的探测点坐标矩阵。
    shape : tuple[int, int]
        探测网格的二维形状 (H, W)。
    X : ndarray, shape (N, 2)
        原始厘米单位的观测花朵坐标 [x3, x4]。
    y : ndarray, shape (N,)
        观测花朵的真实类别标签（0, 1, 2）。
    """
    if isinstance(state, dict):
        W = state["W"]
        b = state["b"]
        xx = state.get("xx")
        yy = state.get("yy")
        title = state.get("title")
        epoch = state.get("epoch")
        train_acc = state.get("train_acc")
        val_acc = state.get("val_acc")
    else:
        W, b = state
        xx = yy = title = epoch = train_acc = val_acc = None

    # 若未显式传入网格坐标矩阵，则依据默认绘图范围构造与 main.py 一致的网格
    if xx is None or yy is None:
        h, w = shape
        xx, yy = np.meshgrid(np.linspace(0.6, 7.3, w), np.linspace(-0.1, 2.8, h))

    # 利用保存的线性参数前向计算各类得分并取最大值对应类别
    scores = grid @ W + b
    region = scores.argmax(axis=1).reshape(shape)

    ax.clear()
    ax.contourf(
        xx,
        yy,
        region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=PASTEL_CMAP,
        norm=CLASS_NORM,
        alpha=0.92,
        zorder=1,
    )
    ax.contour(
        xx,
        yy,
        region,
        levels=[0.5, 1.5],
        colors=BOUNDARY_INK,
        linewidths=1.2,
        zorder=2,
    )
    for class_id, name in enumerate(SPECIES_NAMES):
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            color=POINT_COLORS[class_id],
            s=22,
            edgecolors="white",
            linewidths=0.5,
            label=name,
            zorder=3,
        )

    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))
    ax.set_xlabel("Petal length $x_3$ (cm)", fontsize=9.5)
    ax.set_ylabel("Petal width $x_4$ (cm)", fontsize=9.5)

    if title is not None:
        ax.set_title(title, fontsize=10.5, fontweight="bold")
    elif epoch is not None:
        if train_acc is not None and val_acc is not None:
            ax.set_title(
                f"Epoch {int(epoch)}  (Train {train_acc:.1%} / Val {val_acc:.1%})",
                fontsize=10.5,
                fontweight="bold",
            )
        else:
            ax.set_title(f"Epoch {int(epoch)}", fontsize=10.5, fontweight="bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# Task #4 扩展 A — 3D 决策平面与概率探测叠加 + 固定花瓣宽度概率切片
def plot_overlay_and_slices_3d(model, X, y, out_path):
    """组合展示 3D 决策平面与概率探测点叠加视图，并辅以三个花瓣宽度截面切片。"""
    classes = list(model.classes_)
    virginica_col = classes.index(2)
    w2, w3, w4 = model.coef_[0]
    b = float(model.intercept_[0])

    fig = plt.figure(figsize=(13.5, 5.4), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.45])

    # 左图：3D 概率探测点 + P=0.5 决策平面叠加
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    x2_min, x2_max = float(X[:, 0].min()) - 0.1, float(X[:, 0].max()) + 0.1
    x3_min, x3_max = float(X[:, 1].min()) - 0.15, float(X[:, 1].max()) + 0.15
    z_min, z_max = float(X[:, 2].min()) - 0.1, float(X[:, 2].max()) + 0.1

    g2, g3, g4 = np.meshgrid(
        np.linspace(x2_min, x2_max, 11),
        np.linspace(x3_min, x3_max, 15),
        np.linspace(z_min, z_max, 11),
        indexing="ij",
    )
    probes = np.column_stack([g2.ravel(), g3.ravel(), g4.ravel()])
    p_virg = model.predict_proba(probes)[:, virginica_col]

    sc = ax3d.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=p_virg,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=13,
        alpha=0.28,
        edgecolors="none",
        depthshade=False,
    )

    x2_surf, x3_surf = np.meshgrid(
        np.linspace(x2_min, x2_max, 40),
        np.linspace(x3_min, x3_max, 40),
    )
    x4_surf = -(w2 * x2_surf + w3 * x3_surf + b) / w4
    x4_surf = np.where((x4_surf >= z_min) & (x4_surf <= z_max), x4_surf, np.nan)
    ax3d.plot_surface(
        x2_surf,
        x3_surf,
        x4_surf,
        color="#E11D48",
        alpha=0.28,
        edgecolor="#9F1239",
        linewidth=0.22,
        rstride=4,
        cstride=4,
    )

    for class_id, marker, color, name in [
        (1, "o", POINT_COLORS[1], "versicolor"),
        (2, "^", POINT_COLORS[2], "virginica"),
    ]:
        mask = y == class_id
        ax3d.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            color=color,
            marker=marker,
            s=36,
            edgecolors="#111827",
            linewidths=0.65,
            depthshade=False,
            label=name,
        )

    ax3d.set_xlim(x2_min, x2_max)
    ax3d.set_ylim(x3_min, x3_max)
    ax3d.set_zlim(z_min, z_max)
    ax3d.set_xticks([2.0, 2.5, 3.0, 3.5])
    ax3d.set_xlabel("Sepal width $x_2$ (cm)", labelpad=6, fontsize=9.5)
    ax3d.set_ylabel("Petal length $x_3$ (cm)", labelpad=6, fontsize=9.5)
    ax3d.set_zlabel("Petal width $x_4$ (cm)", labelpad=6, fontsize=9.5)
    ax3d.set_title("(a) 3D Decision Plane + Probability Probes", fontsize=11, fontweight="bold", pad=8)
    ax3d.view_init(elev=22, azim=-128)
    handles, labels = ax3d.get_legend_handles_labels()
    handles.append(Patch(facecolor="#E11D48", edgecolor="#9F1239", alpha=0.40))
    labels.append("$P(\\mathrm{virginica})=0.5$ plane")
    ax3d.legend(handles, labels, loc="upper left", fontsize=8.5, framealpha=0.9)

    # 右图：三个固定花瓣宽度 x4 截面的 2D 概率切片（反映决策线随 x4 增大而下移）
    sub_gs = gs[0, 1].subgridspec(1, 3, wspace=0.08)
    slice_widths = (1.2, 1.8, 2.4)
    levels = np.linspace(0.0, 1.0, 11)
    s_x2, s_x3 = np.meshgrid(np.linspace(x2_min, x2_max, 90), np.linspace(x3_min, x3_max, 90))
    slice_axes = []
    last_cf = None

    for idx, x4_val in enumerate(slice_widths):
        ax_s = fig.add_subplot(sub_gs[0, idx])
        slice_axes.append(ax_s)
        slice_pts = np.column_stack([s_x2.ravel(), s_x3.ravel(), np.full(s_x2.size, x4_val)])
        p_slice = model.predict_proba(slice_pts)[:, virginica_col].reshape(s_x2.shape)
        last_cf = ax_s.contourf(s_x2, s_x3, p_slice, levels=levels, cmap="viridis", vmin=0.0, vmax=1.0)
        if p_slice.min() < 0.5 < p_slice.max():
            ax_s.contour(s_x2, s_x3, p_slice, levels=[0.5], colors="#FFE4E6", linewidths=1.5, linestyles="--")

        # 叠加落在切片附近 (|x4 - x4_val| <= 0.2 cm) 的观测样本，直观展示截面拟合情况
        near = np.abs(X[:, 2] - x4_val) <= 0.2
        for class_id, marker, color in [(1, "o", POINT_COLORS[1]), (2, "^", POINT_COLORS[2])]:
            m = near & (y == class_id)
            if np.any(m):
                ax_s.scatter(
                    X[m, 0],
                    X[m, 1],
                    color=color,
                    marker=marker,
                    s=34,
                    edgecolors="white",
                    linewidths=0.75,
                )

        ax_s.set_title(f"(b{idx + 1}) $x_4 = {x4_val:.1f}$ cm", fontsize=10.5, fontweight="bold")
        ax_s.set_xlabel("$x_2$ (cm)", fontsize=9.5)
        if idx == 0:
            ax_s.set_ylabel("Petal length $x_3$ (cm)", fontsize=9.5)
        else:
            ax_s.set_yticklabels([])
        ax_s.tick_params(labelsize=8.8)

    cbar = fig.colorbar(
        last_cf,
        ax=slice_axes,
        ticks=np.linspace(0.0, 1.0, 6),
        shrink=0.90,
        pad=0.03,
    )
    cbar.set_label("$P(\\mathrm{virginica})$", fontsize=10)
    fig.suptitle(
        "Task #4 Extension A: 3D Boundary Overlay and Cross-Sectional Probability Slices",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
