"""运行 Task #4 扩展可视化并汇总模型定量指标。

输出内容（保存在 outputs/ 目录）：
1. overlay_3d.png       : 3D 决策平面与概率探测点叠加 + 花瓣宽度切片对比
2. learning_replay.png  : Epoch 0 / 15 / 300 决策区域快照 + 训练/验证准确率演化曲线
3. learning_replay.gif  : Epoch 0 -> 300 决策边界动态演进动画
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import SPECIES_NAMES, draw_frame, plot_overlay_and_slices_3d


def build_learning_replay(
    data_dir: Path,
    out_dir: Path,
    X: np.ndarray,
    y: np.ndarray,
    scaler: StandardScaler,
):
    """基于保存的模型状态生成关键帧对比图、准确率曲线以及 GIF 动画。"""
    with np.load(data_dir / "learning_states.npz") as npz:
        weights = npz["weights"]  # (301, 2, 3)
        biases = npz["biases"]    # (301, 3)

    history = np.genfromtxt(data_dir / "learning_history.csv", delimiter=",", names=True)
    epochs = history["epoch"].astype(int)
    train_acc = history["train_accuracy"]
    val_acc = history["val_accuracy"]

    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid_raw = np.column_stack([xx.ravel(), yy.ravel()])
    grid_scaled = scaler.transform(grid_raw)

    # 1. 静态综合图：上方三个关键轮次决策边界，下方完整 0-300 epoch 准确率曲线
    key_epochs = (0, 15, 300)
    fig = plt.figure(figsize=(12.6, 6.8), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.95])

    for col, ep in enumerate(key_epochs):
        ax = fig.add_subplot(gs[0, col])
        draw_frame(
            ax,
            {
                "W": weights[ep],
                "b": biases[ep],
                "xx": xx,
                "yy": yy,
                "epoch": ep,
                "train_acc": float(train_acc[ep]),
                "val_acc": float(val_acc[ep]),
            },
            grid_scaled,
            xx.shape,
            X,
            y,
        )
        if col > 0:
            ax.set_ylabel("")
        if col == 0:
            ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

    ax_acc = fig.add_subplot(gs[1, :])
    ax_acc.plot(epochs, train_acc, color="#1D67C8", linewidth=2.0, label="Training accuracy (n = 105)")
    ax_acc.plot(epochs, val_acc, color="#D55E00", linewidth=2.0, linestyle="--", label="Validation accuracy (n = 45)")

    anno_offsets = {
        0: (14, 16),
        15: (22, -38),
        300: (-118, -34),
    }
    for ep in key_epochs:
        ax_acc.axvline(ep, color="#64748B", linestyle=":", linewidth=1.1, alpha=0.8)
        ax_acc.scatter([ep, ep], [train_acc[ep], val_acc[ep]], color=["#1D67C8", "#D55E00"], s=36, zorder=5)
        offset_x, offset_y = anno_offsets[ep]
        ax_acc.annotate(
            f"Epoch {ep}\nTrain {train_acc[ep]:.1%}, Val {val_acc[ep]:.1%}",
            xy=(ep, val_acc[ep]),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            fontsize=8.6,
            arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.9},
            bbox={"facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.95, "pad": 2.5},
        )

    ax_acc.set_xlim(-5, 305)
    ax_acc.set_ylim(0.18, 1.05)
    ax_acc.set_xlabel("Training epoch (saved linear classifier state)", fontsize=10.5)
    ax_acc.set_ylabel("Classification accuracy", fontsize=10.5)
    ax_acc.set_title("Training and Validation Accuracy across Saved States (Epochs 0–300)", fontsize=11, fontweight="bold")
    ax_acc.grid(color="#94A3B8", alpha=0.22, linestyle="--", linewidth=0.7)
    ax_acc.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=9.5)
    ax_acc.spines["top"].set_visible(False)
    ax_acc.spines["right"].set_visible(False)

    fig.suptitle(
        "Task #4 Extension B: Saved-State Decision Boundary Replay & Learning Curve",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_dir / "learning_replay.png", dpi=180)
    plt.close(fig)

    # 2. 动态 GIF 回放：前期边界变化快取密帧，后期趋稳适当抽帧，兼顾流畅度与文件体积
    frame_epochs = (
        list(range(0, 21, 1))
        + list(range(25, 100, 5))
        + list(range(100, 301, 20))
    )
    if frame_epochs[-1] != 300:
        frame_epochs.append(300)

    frames = []
    fig_gif, ax_gif = plt.subplots(figsize=(6.4, 4.6), layout="constrained")
    for ep in frame_epochs:
        draw_frame(
            ax_gif,
            {
                "W": weights[ep],
                "b": biases[ep],
                "xx": xx,
                "yy": yy,
                "epoch": ep,
                "train_acc": float(train_acc[ep]),
                "val_acc": float(val_acc[ep]),
            },
            grid_scaled,
            xx.shape,
            X,
            y,
        )
        ax_gif.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
        buf = io.BytesIO()
        fig_gif.savefig(buf, format="png", dpi=120)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    plt.close(fig_gif)

    durations = [160] * (len(frames) - 1) + [1200]
    frames[0].save(
        out_dir / "learning_replay.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"SAVED learning_replay.png and learning_replay.gif ({len(frames)} frames)")
    for ep in key_epochs:
        print(
            f"  State {ep:3d}: train={train_acc[ep]:.4f} ({train_acc[ep]:.1%}), "
            f"val={val_acc[ep]:.4f} ({val_acc[ep]:.1%})"
        )


def print_detailed_diagnostics(X, y, train, val, scaler, X3, y3, model3):
    """输出与实验报告对应的精确数值指标（验证集准确率、错分样本、3D 平面方程）。"""
    print("\n=== Detailed Model Diagnostics ===")
    for name, model in [
        ("LogisticRegression", LogisticRegression(max_iter=500)),
        ("RandomForest", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]:
        model.fit(scaler.transform(X[train]), y[train])
        X_val_scaled = scaler.transform(X[val])
        preds = model.predict(X_val_scaled)
        probs = model.predict_proba(X_val_scaled)
        correct = int((preds == y[val]).sum())
        train_acc = model.score(scaler.transform(X[train]), y[train])
        val_acc = correct / len(val)
        print(f"\n[{name}] Train acc = {train_acc:.4f}, Val acc = {correct}/{len(val)} ({val_acc:.1%})")
        mis_idx = np.where(preds != y[val])[0]
        print(f"  Misclassified validation samples ({len(mis_idx)}):")
        for k in mis_idx:
            row_id = int(val[k])
            true_name = SPECIES_NAMES[y[row_id]]
            pred_name = SPECIES_NAMES[preds[k]]
            print(
                f"    Iris row #{row_id:3d}: x3={X[row_id, 0]:.1f} cm, x4={X[row_id, 1]:.1f} cm | "
                f"true={true_name}, pred={pred_name}, probs={np.round(probs[k], 3)}"
            )

    w2, w3, w4 = model3.coef_[0]
    b = float(model3.intercept_[0])
    train3_acc = model3.score(X3, y3)
    preds3 = model3.predict(X3)
    mis3 = int((preds3 != y3).sum())
    print("\n[3D Binary LogisticRegression]")
    print(f"  classes_ = {model3.classes_.tolist()}")
    print(f"  w2={w2:.4f}, w3={w3:.4f}, w4={w4:.4f}, b={b:.4f}")
    print(f"  100-sample fit accuracy = {100 - mis3}/100 ({train3_acc:.1%}), misclassified = {mis3}")


def main():
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    out_dir = root / "outputs"
    out_dir.mkdir(exist_ok=True, parents=True)

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])

    # Task #4 扩展 A：3D 边界与概率融合 + 切片图
    mask = y > 0
    X3, y3 = iris.data[mask][:, [1, 2, 3]], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    plot_overlay_and_slices_3d(model3, X3, y3, out_dir / "overlay_3d.png")
    print("SAVED overlay_3d.png")

    # Task #4 扩展 B：保存状态回放 + 准确率曲线 + GIF
    build_learning_replay(data_dir, out_dir, X, y, scaler)

    # 输出精确分析数值
    print_detailed_diagnostics(X, y, train, val, scaler, X3, y3, model3)


if __name__ == "__main__":
    main()
