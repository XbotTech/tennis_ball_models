# Joint4 合并 TCN

在仓库根目录执行下列命令。环境配置见[仓库首页](../README.md)。推理只需要 Joint4 ONNX 和轨迹输入。训练沿用冻结的 Joint3，分别学习网前回合结束修正和击球后的深度修正，再将两部分接入一个图。初始 Joint3 在训练期间保持冻结。

## 数据与权重

默认根目录为 `/mnt/data_7t/chenpeng/project/tools/tennis_ball/action_recog_tcn`，也可设置 `TCN_ROOT`。以下均相对该根目录，具体定义见 [paths.py](paths.py)。

| 路径 | 用途 |
| --- | --- |
| `current/models/A_G.onnx` | 默认推理模型 |
| `experiments/20261223_161558_reviewed_KEtr/` | split.json、target.json、train_kin_labels.npy |
| `experiments/20261222_joint3d/` | 训练和验证窗口索引、几何评估分组 |
| `experiments/20261223_luna_joint_review/` | train_input.npy、train_aug.npz |
| `experiments/20261223_luna_joint_review/review044/` | joint3/A_G.onnx、val_x.npy |
| `experiments/20261223_luna_joint_review/review046/` | train_feat.npy、aug_feat.npy、net_feat.npy 和导出验证用 clip.npz |
| `experiments/20261223_scratch/` | 干净、扰动和观测窗口 |
| `experiments/20261223_kinetic/` | train_clean_raw.npy、train_stress_raw.npy |
| `experiments/20261223_ballistic/stable_4200.pt` | 生成深度监督信号的冻结网络 |

```bash
python tcn/check.py
python tcn/infer.py --example --out example_joint4.json
```

检查会验证划分、读取 25 个外部输入、核对 Joint3 哈希并执行一次 CPU 前向。示例从服务器读取已有轨迹，输出文件必须尚不存在。

## 训练和导出

选择空闲 GPU，示例使用进程可见的第一张卡。每次指定新的输出目录。

```bash
export CUDA_VISIBLE_DEVICES=0
python tcn/train.py --rebuild-features --out runs/joint4
python tcn/evaluate.py --cuda --geometry --model runs/joint4/joint4/A_G.onnx
python tcn/infer.py --cuda --example --model runs/joint4/joint4/A_G.onnx --out runs/joint4/example.json
```

1. `netdata.py` 用 Joint3 计算初始预测，`netaugment.py` 在训练窗口合成网前遮挡、间断和球心扰动。重建时使用 68 条训练视频产生 10,321 个变体。不加 `--rebuild-features` 时通过只读输入链接复用服务器三份特征缓存，两个模块仍执行训练。
2. `fitnet.py` 学习 36 维特征上的分类与时差，固定种子 5061，训练 1,650 步。`fit_depth.py` 结合合成真值训练深度重置模块，固定种子 2297，训练 850 步。
3. 输出目录包含 net.pt、depth.pt、depth_fit.json 和 joint4/A_G.onnx。导出阶段用不同批量核对 ONNX 与 PyTorch 输出。重新导出可运行 `python tcn/export.py --run runs/joint4 --name reexport`。生成的模型写入 reexport 子目录。不同标签写入元数据，文件哈希会相应变化。

## 自定义轨迹推理

```bash
python tcn/infer.py --input track.json --model runs/joint4/joint4/A_G.onnx --out prediction.json
```

track.json 为一个对象，单段视频中应保持同一机位。传入以下字段。

| 字段 | 格式 |
| --- | --- |
| `fps` | 30，其他帧率请先按时间戳重采样 |
| `size` | 图像宽、高组成的数组，单位像素 |
| `points` | 按帧排列的球心像素坐标对，缺失帧用 null 占位 |
| `corners` | 可选。双打外线四角的像素坐标对，顺序为近左、近右、远右、远左。允许投影点超出画面 |

模型输入为 `[B,256,13]`，依次为归一化球心、位移、八个场地坐标和可见性。离线按 16 帧步长进行加权融合。输出 events 包含击球和落地帧，击球带 volley_score 和 is_volley。rallies 为从零开始的闭区间。提供有效标定时才输出逐帧 xyz_m，顺序为从左向右、从远端到底线近端、离地高度，单位为米。回合外的密集输出不宜作为有效球路。该接口使用离线窗口，分批实时提交时序可能略有差异。

## 评估

`python tcn/evaluate.py --cuda --geometry` 默认评估现用权重。省略 `--cuda` 可使用 CPU。54 条验证视频共 20,674 个窗口。击球与落地按同类事件 ±5 帧一一匹配，截击在匹配击球中统计。回合要求两端分别在 ±30 帧内。几何项在独立窗口上比较三维坐标，保留原有分组和有效掩码。

现用模型参考 F1 为击球 91.23%、落地 89.21%、截击 76.38%、回合 69.94%。合成窗口分组平均距离误差约 0.527 米，观测窗口两组约 0.279 和 0.395 米。观测目标来自既有估计，不代表逐帧实测三维真值。
