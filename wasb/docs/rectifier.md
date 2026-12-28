# 轨迹修正模块（Rectifier / InpaintNet）

参考 TrackNetV3 的 **Trajectory Rectification**：检测器输出坐标序列后，用一个
1D 时序网络把漏检/遮挡造成的轨迹空洞补回来。本仓库把它做成 **二阶段可选后处理**，
WASB 检测器本身不改。

## TrackNetV3 是怎么做的

### 1. 两阶段

1. 训练 TrackNet（热图检测）；
2. 用 TrackNet 在 train/val/test 上生成预测，训练 InpaintNet（轨迹修正）。

### 2. 样本构建

`generate_mask_data.py` 跑 TrackNet，`test.py --save_inpaint_mask` 写出：

```text
<match>/predicted_csv/<rally>_ball.csv
Frame, X, Y, Visibility, Inpaint_Mask, X_GT, Y_GT, Visibility_GT
```

`Inpaint_Mask` 由 `generate_inpaint_mask` 生成：

- 扫描 `Visibility == 0` 的连续空洞；
- 只有空洞前后 `Y > th_h`（球还在画面内）才标 1；
- 球飞出画面的空洞不标；
- 生成训练 mask 用 `th_h=30`，推理用 `th_h = h*0.05`。

`Shuttlecock_Trajectory_Dataset(data_mode='coordinate')`：

- 每个样本是 **16 帧滑窗**，训练 `sliding_step=1`，验证 `step=seq_len`；
- 返回 `(id, coor_pred, coor, vis, vis_pred, inpaint_mask)`；
- 坐标按图像宽高归一化到 `[0,1]`；
- 训练时尾部不足 16 帧的窗口直接丢掉。

### 3. 训练（`train.py:train_inpaintnet`）

```python
mask = 二项分布(mask_ratio=0.3)
inpaint_mask = vis_gt & mask
coor_pred = coor_pred * (1 - inpaint_mask)
refine = model(coor_pred, inpaint_mask)
loss = MSE(refine * inpaint_mask, coor_gt * inpaint_mask)
```

- InpaintNet：1D U-Net，输入 `(x, y, mask)`，约 0.52M 参数；
- Adam，lr=1e-3，300 epoch，batch 32，StepLR，梯度裁剪 1；
- 注意：dataset 里的真实 `inpaint_mask` 在训练时被丢掉，训练用随机 mask；
  真实 mask 只在评测/推理时用。

### 4. 推理

- 先生成 mask（预测 visibility 的空洞）；
- 16 帧滑窗（step=1，temporal ensemble）；
- 只替换 mask=1 的帧：`inpaint*mask + pred*(1-mask)`；
- 坐标过小置 0，表示不可见。

## 本仓库实现

### 文件

| 文件 | 作用 |
|---|---|
| `ball_detect/models/rectifier.py` | `RectifierNet`（1D U-Net）+ `rectify_sequence` 滑窗推理 |
| `ball_detect/datasets/rectifier.py` | 从预测 CSV 构建 16 帧窗口 |
| `ball_detect/tools/dump_wasb_predictions.py` | 跑 WASB 生成 rectifier 训练数据 |
| `ball_detect/engine/train_rectifier.py` | 训练脚本 |
| `ball_detect/tools/eval_rectifier.py` | 验证集上对比 WASB / 线性插值 / rectifier |
| `ball_detect/gap_fill.py` | 连续空洞 mask + 线性插值基线（推理/评测共用） |
| `configs/tennis/wasb_rectifier_seq16_base.yaml` | 训练配置 |

### 1. 生成训练数据

```bash
.venv/bin/python -m ball_detect.tools.dump_wasb_predictions \
    --weights runs/tennis/wasb_512_v4_musgd_all_ema_supp/last.pt \
    --out runs/tennis/rectifier_data/wasb_preds \
    --max-per-source 60 --batch 8 --device cuda:4
```

输出：

```text
<out>/<source>/<clip>.csv
<out>/manifest.json
```

CSV 列：`frame,x,y,vis,gt_x,gt_y,gt_vis,inpaint_mask`。坐标是原图像素。

### 2. 训练

```bash
.venv/bin/python -m ball_detect.engine.train_rectifier \
    --config configs/tennis/wasb_rectifier_seq16_base.yaml --device cuda:4
```

- 与 TrackNetV3 一致：**训练只用随机 mask**（`mask_ratio=0.3`，只挖 GT 可见帧），
  WASB 预测生成的真实空洞 mask 只用于验证/推理；
- 只对 GT 可见帧算 MSE；
- best 按验证集 masked MAE 选。

#### 训练 mask 分布（v5-contig 起）

原版 TrackNetV3 用逐帧伯努利散点（`mask_ratio=0.3`），但推理时补的是**连续空洞**。
散点训练会让模型只会"抄左右邻居"，在真实空洞上打不过线性插值。`data.mask_mode`
控制训练 mask 的采样方式：

| 值 | 含义 |
|---|---|
| `scatter` | 原版逐帧伯努利（默认，保持向后兼容） |
| `contiguous` | 随机 1~2 段连续空洞，长度 1..`mask_max_gap`，含贴窗口边缘的段 |
| `mixed` | 以 `contiguous_prob` 概率抽连续段，否则散点 |

`configs/tennis/wasb_rectifier_seq16_v5_contig.yaml` 用 `mixed`（`contiguous_prob=0.7`，
`mask_max_gap=10`，`mask_max_cover=12`）。在 GT 可见帧上人造空洞对比（gap 2–10）：
mean 误差 12.33 → 9.33 px，p90 37.9 → 24.4 px，10px 内命中率 74.6% → 78.0%。

#### 数据混合（gtmix）

`configs/tennis/wasb_rectifier_seq16_gtmix_full.yaml` 在合成 manifest 时混入
三路数据（GT 全量 / 旧模型预测 / 落点事件窗口），并设 `gt_input_prob=0.5`：
一半窗口的输入坐标用 GT、一半用旧模型预测，目标始终是 GT。这样模型既见到
干净输入，也见到真实推理时的噪声输入。

### 3. 推理时调用

rectifier 只做后处理，不绑定具体检测器。推理管线拿到逐帧坐标后：

```python
from ball_detect.gap_fill import gap_mask
from ball_detect.models.rectifier import load_rectifier, rectify_sequence

model, cfg = load_rectifier("runs/tennis/.../best.pt", device="cuda")
# preds: [(x, y) | None]，原图像素；None = 该帧无检测
mask = gap_mask(preds, max_gap=10, height=h, y_th_frac=0.05)
preds = rectify_sequence(model, preds, mask, width=w, height=h,
                         seq_len=cfg.get("seq_len", 16), device="cuda")
```

- 只修正 **visibility=0 的连续空洞**（TrackNetV3 口径），暂不处理飞点；
- `max_gap=10`：只修 <=10 帧的连续空洞，长空洞保持不可见；
- `rectify_sequence` 只替换 `mask=True` 的帧，可见帧原样保留；
- 修正应在普通线性补帧（`fill_gaps`）之前做。

### 4. 验证与对比

```bash
# val clip 上对比 WASB / 线性插值 / rectifier
.venv/bin/python -m ball_detect.tools.eval_rectifier \
    --manifest runs/tennis/rectifier_data/wasb_preds_v5/manifest.json \
    --rectifier-checkpoint runs/tennis/wasb_rectifier_seq16_v5_contig/best.pt \
    --device cuda:4 --synthetic-samples 40 \
    --json-out runs/tennis/rectifier_eval_val_contig.json
```

指标分两层：全部帧 P/R/F1，以及**仅空洞帧**的补点误差。线性插值和 rectifier
修的是同一批 mask 帧，可以直接对比；`--synthetic-samples` 会在 GT 可见帧上
人造连续空洞，单独衡量重建能力。

#### 评测口径（重要）

按 clip 记录随机划分 train/val 会泄漏：同一个 manifest 里，同一段画面可能以
`gt/`、`pred_v5/`、`event/` 多个 source 各出现一次，按记录划分会让训练集和
验证集出现完全相同的片段。在 `combined_gt_pred_events` 上实测：val 的 216 个
clip 中，82 个（38%）与训练集是同一片段，182 个（84%）来自同一视频。

因此模型对比时，val 必须按**视频**划分，或在评测前剔除训练集出现过的片段。
`eval_rectifier` 支持传入已过滤的 manifest（配合 `--split val --val-ratio 1.0`
可对整个 manifest 评测）。

#### 已跑结果（仅作参考）

- `wasb_rectifier_seq16_gtmix_full`（seq16，mask mixed，GT/预测/事件三路数据）：
  训练 val best masked MAE **0.007098**，线性基线 0.009170。**该数字受上述泄漏影响偏高。**
- 剔除泄漏片段（只剩 6 个可用 val clip / 14 个空洞帧，真实空洞样本不足）后，
  人造连续空洞重建 mean：gtmix **3.00 px**、v5_contig 3.57 px、线性插值 5.34 px。

## 已知限制

1. **只修空洞**：与 TrackNetV3 一致，mask 只来自预测 visibility=0 的连续区间；
   可见帧上的飞点暂不处理。后续要修飞点，需要额外 mask 来源（跳变/残差检测），
   并重新训练。
2. **没有 visibility head**：rectifier 只回归坐标，不判断“这帧有没有球”。
   长空洞靠 `max_gap` 限制，避免在球出画时凭空补点。
3. **训练/推理 mask 分布**：原版用随机散点 mask、推理是连续空洞，这是 TrackNetV3
   原版就有的 gap。v5-contig 起可用 `data.mask_mode: mixed` 训练连续段（见上），
   已在该配置上验证有效；`scatter` 仍保留用于复现原版。
4. **训练数据依赖 WASB 预测**：需要先跑 `dump_wasb_predictions`；预测质量决定
   rectifier 的上限。
