# Project 2: Iris 分类器可视化（Matplotlib）

深圳大学《Python 程序设计》Project 2 作业代码、输出结果与实验报告源码。

- 姓名：胡书奇（2025040061）
- 指导教师：樊超

## 目录结构

```text
.
├── main.py                      # 课程提供的数据加载、模型训练与绘图调度脚本
├── tasks.py                     # 核心绘图函数实现（Task #1 ~ #4）
├── run_extensions.py            # Task #4 扩展生成脚本与详细诊断统计
├── requirements.txt             # Python 依赖列表
├── README.md                    # 运行与复现说明
├── data/
│   ├── learning_states.npz      # 已保存的 0~300 轮线性分类器参数 (W, b)
│   └── learning_history.csv     # 0~300 轮训练集与验证集准确率记录
├── outputs/                     # 生成的全部可视化结果
│   ├── logistic_regions.png     # Task #1: 逻辑回归 2D 决策区域
│   ├── logistic_probabilities.png # Task #1: 逻辑回归三类概率热力图
│   ├── forest_regions.png       # Task #1: 随机森林 2D 决策区域
│   ├── forest_probabilities.png # Task #1: 随机森林三类概率热力图
│   ├── boundary_3d.png          # Task #2: 3D 二分类决策平面
│   ├── probability_3d.png       # Task #3: 3D 概率分布空间
│   ├── overlay_3d.png           # Task #4 扩展 A: 3D 平面+概率叠加与切片
│   ├── learning_replay.png      # Task #4 扩展 B: 边界演化快照与准确率曲线
│   └── learning_replay.gif      # Task #4 扩展 B: Epoch 0~300 动态演化动画
└── report/                      # 实验报告 Overleaf 源码（XeLaTeX）
    ├── main.tex
    ├── make_overview_fig.py
    └── figs/
```

## 实现内容

在 `tasks.py` 与 `run_extensions.py` 中完成了以下模块，保持绘图与模型拟合完全分离：

1. **Task #1 · 二维分类器对比**
   - `plot_regions(ax, xx, yy, region, X, y)`：绘制 160×120 探测网格的预测类别填色区域、类别分界等高线，并叠加 150 条实测鸢尾花散点与单位标注。
   - `plot_probabilities(axes, xx, yy, probabilities, class_names)`：按物种绘制 3 个概率面板，统一使用 0–1 色标与共享 colorbar，并标注 \(P=0.5\) 等概率虚线。
2. **Task #2 · 三维二分类决策平面**
   - `plot_boundary_3d(ax, model, X, y)`：基于原始厘米单位下的二分类逻辑回归系数 \((w_2, w_3, w_4, b)\)，求解 \(P(\text{virginica})=0.5\) 平面 \(x_4 = -(w_2 x_2 + w_3 x_3 + b)/w_4\)，裁剪到数据范围盒内并与 100 条观测样本同图渲染。
3. **Task #3 · 三维空间概率分布**
   - `plot_probability_3d(ax, model, X, y)`：按 `model.classes_` 定位 `virginica` 概率列，在 \(11 \times 15 \times 11 = 1{,}815\) 个三维探测点上采样并用固定 0–1 色标可视化，同时叠加描边实测样本。
4. **Task #4 · 自定义扩展可视化**
   - **扩展 A（`plot_overlay_and_slices_3d`）**：将 3D 决策平面与三维概率探测点叠加，并在右侧补充 \(x_4 \in \{1.2, 1.8, 2.4\}\text{ cm}\) 三个花瓣宽度截面的 2D 概率切片与邻近样本分布。
   - **扩展 B（`draw_frame` 与 `build_learning_replay`）**：直接读取 `data/learning_states.npz` 与 `data/learning_history.csv`，在不重新训练的前提下生成 Epoch 0 / 15 / 300 边界演化对比图、完整准确率曲线以及 47 帧动态学习过程 GIF。

## 环境安装与复现步骤

在项目根目录下执行（Python 3.10+）：

```bash
python3 -m pip install -r requirements.txt

# 1. 运行课程主流程并校验全部必做绘图函数（应输出 Unfinished plotting calls: 0）
python3 main.py --completed

# 2. 生成 Task #4 扩展图表、GIF 动画并打印详细定量诊断
python3 run_extensions.py
```

## 预期运行结果

```text
logistic validation accuracy 0.9111111111111111
forest validation accuracy 0.9555555555555556
SAVED logistic_regions
SAVED logistic_probabilities
SAVED forest_regions
SAVED forest_probabilities
SAVED boundary_3d
SAVED probability_3d
Unfinished plotting calls: 0
SAVED overlay_3d.png
SAVED learning_replay.png and learning_replay.gif (47 frames)
  State   0: train=0.2667 (26.7%), val=0.2667 (26.7%)
  State  15: train=0.7048 (70.5%), val=0.6889 (68.9%)
  State 300: train=0.9714 (97.1%), val=0.9111 (91.1%)
```
