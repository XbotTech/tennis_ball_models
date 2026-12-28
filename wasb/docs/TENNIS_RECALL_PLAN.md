# 网球热图检测：召回优化实验计划

> 适用：WASB HRNet / TrackNet 网球热图这条线（`ball_detect/engine/train_wasb.py`）。
> 与 [TENNIS_LOSS_ABLATION_PLAN.md](TENNIS_LOSS_ABLATION_PLAN.md) 互补：那份只收「部署零成本」的
> loss 改动；本计划把**数据、采样、训练策略**也纳入，但推理口径始终固定。

## 一、约束与口径

- **部署口径固定**：3 帧输入、640×360、binary 圆盘 r=2.5、concomp 解码、阈值 0.5。
  任何改网络输出/解码/帧数的方案都只能作为对照，不能上线。
- **部署侧有多轨迹构建模块**，可以过滤误报，所以优化目标**优先召回**；但 precision 不能明显恶化
  （暂定 P ≥ 0.95 作为人工观察线，**不作为选 best 的硬门槛**）。
- **不再使用飞点率（fly_rate）**：它不进入 best 选择、不进实验结论。评估只看 P / R / F1 / MDE。
- 评估集：
  - 主集 `val/261127`（20 段整段视频，11,571 样本）；
  - 分集 `val/tracknetv1 g8-10`、`val/gameset`；
  - **逐 clip** 输出（`heatmap_eval.py --per-clip-out`）用于定位低召回样本。

## 二、现状（2026-11-28）

当前最好模型 `runs/tennis/wasb_640_official_adamw40_v2/best_f1.pt` 在新验证集上：

| 模型 | P | R | F1 | MDE |
|---|---:|---:|---:|---:|
| v2 best（基线） | 0.9780 | 0.9159 | 0.9460 | 0.87 |
| v3-ft（加 261127 微调） | 0.9796 | 0.9071 | 0.9420 | 0.86 |

召回短板（逐 clip，基线模型）：

| 子集 | P | R | F1 |
|---|---:|---:|---:|
| 46 段 tennis_games（同域） | 0.9841 | 0.9692 | 0.9766 |
| 6 段完整比赛（新域） | 0.8367 | **0.5505** | 0.6641 |

同域里 4 段偏低：`261127_002`（R 0.805）、`_014`（0.831）、`_008`（0.839）、`_003`（0.840）。

> 注意：261127 对 v2 是**没见过的数据**，低召回首先是泛化问题；「训练集里没学到」要用
> 模型跑它自己的训练集来判断（见 D1）。

### D1/D3 初步结论（2026-11-28）

- v2 best 在自己的训练集（620 clip / 101,834 样本）上：**P 0.9789 / R 0.9865 / F1 0.9827**，
  逐 clip 召回中位 **0.985**，R<0.9 的只有 20 个 clip（其中 ≥10 个可见帧的 17 个）。
- **这 17 个低召回 clip 全部来自 racketvision**。
- 标注审计：racketvision / tracknetv1 / 261127 的 visible 帧没有空坐标、非数值或越界；
  gridtracknet 只有 1 个历史越界点（`match98/0425`，已知）。**低召回不是标注错误**。
- 原因：racketvision 是**跳帧视频**，GT 相邻可见帧位移中位 **27.9 px**、p90 68 px，
  而 tracknetv1 5.8 px、261127 3.6 px、gridtracknet 3.5 px。3 帧输入跨度过大，属域差异。
- **决策（2026-11-28）：跳帧视频（racketvision）仅用于丰富样本，不作为召回目标**——
  不做针对性过采样/OHEM，不为其单独调参；数据保留在训练集里提供多样性。
- **数据优先级：无跳帧 / 跳帧少的视频优先**（261127、tracknetv1、gridtracknet、gameset）。
  召回分析、阈值选择、实验通过标准都以这些域为准。

## 三、召回手段总览（按性价比排序）

| # | 类别 | 手段 | 预期收益 | 成本 | 风险/副作用 | 仓库现状 |
|---|---|---|---|---|---|---|
| 1 | Loss | **Tversky / Focal-Tversky**（β>α） | 高 | 低 | 精度下降、训练不稳 | ✅ 已实现（`loss.recall`） |
| 2 | Loss | **Focal loss α 调高** | 中 | 极低 | 误报增多 | ✅ 已有（`loss.name: focal` + gamma/alpha） |
| 3 | 采样 | **按 clip 召回过采样 / 样本权重** | 高 | 中 | 过拟合难例 | ⚠️ 已有 `data.epoch_sampling`（按 source 每 epoch 抽样）；按 clip 召回加权仍需实现 |
| 4 | 采样 | **OHEM（batch 内难例重加权）** | 中高 | 中 | 训练噪声放大 | ❌ 需实现 |
| 5 | 策略 | **两阶段：全量→难例微调** | 高 | 低 | 灾难遗忘 | ✅ 配置层面可做 |
| 6 | 数据增强 | degradation / occlusion / blur | 中 | 低 | 训练变慢 | ✅ 已有 |
| 7 | 训练 | 更长训练 / lr 调度 / SWA | 低中 | 低 | 收益不稳定 | ✅ 已有部分 |
| 8 | 推理 | 阈值下调 | 高 | 零 | 误报激增（用户定为最后手段） | ✅ 已有 |
| 9 | 推理 | TTA（flip/多尺度） | 中 | 推理成本↑ | 延迟翻倍 | ❌ |

## 四、实验设计

### D. 诊断（先做，决定后面投哪）

- **D1 训练集自身逐 clip 召回**（进行中）：用 v2 best 跑它自己的 5 个训练 root（约 10 万样本），
  `--per-clip-out` 输出每个 clip 的 R。
  - 若大部分训练 clip R ≥ 0.98 → 问题主要是**泛化/分布**，优先数据与难例；
  - 若不少训练 clip R < 0.9 → 存在**欠拟合/优化**问题，优先 loss、容量、训练长度。
- **D2 漏检归因**：对低召回 clip 抽 50 帧漏检，人工/可视化分类：球太小、运动模糊、出画、标签错、被遮挡。
- **D3 标签审计**：抽样检查低召回 clip 的 `visibility=1` 坐标是否与画面一致。

### P1. Loss 实验（零部署成本，优先）

| 实验 | 配置 | 变量 | 通过标准 |
|---|---|---|---|
| E1.1 Tversky | `wasb_640_official_adamw40_v4_ft_recall.yaml` | `loss.recall: α=0.2 β=0.8 w=0.05` | 新 val R +≥2 点且 P ≥0.95 |
| E1.2 Focal | 复制 v3-ft，`loss.name=focal, gamma=2, alpha=0.75` | alpha | 同上 |
| E1.3 Focal-Tversky | Tversky × `(1-T)^γ`（γ=0.75）或 E1.1+E1.2 叠加 | γ | 比 E1.1 再 +≥0.5 点 |
| E1.4 Unified Focal | 可选，参考 Yeung 2022 | λ/δ/γ | 仅当 E1.1–E1.3 都卡住时 |

**单变量原则**：同一次只改一个 loss 项；lr 固定 5e-5，15 epoch，早停 5。

### P2. 采样与难例（需要小改动）

| 实验 | 实现 | 变量 | 通过标准 |
|---|---|---|---|
| E2.1 source 级每 epoch 采样 | ✅ 已实现 `data.epoch_sampling`（`EpochSamplingSampler`） | 如 `racketvision: 0.25` | 同域指标不掉、epoch 时间下降 |
| E2.1b clip 级过采样 | 待实现 `clip_weights` + 加权采样 | 权重 = (1−R)^k，k=1/2 | 难例 R 提升且整体 P 不掉 >1 点 |
| E2.2 OHEM | 每个 batch 按逐样本 loss 取 top 50% 反传 | ratio | 收敛更快/更稳 |
| E2.3 两阶段微调 | 阶段 1 全量；阶段 2 只喂「R<0.9 的 clip + 20% 旧数据」 | 阶段 2 轮数 | 难例提升且旧域不遗忘 |

> 建议先做 E2.1（实现简单、可解释），OHEM 只在 E2.1 收益不足时再上。

### P3. 数据

- **E3.1 增强强度扫描**：`augmentation.degradation`（模糊/噪声/压缩）开关对照，看难例召回是否提升。
- **E3.2 新域数据**：再收 2–4 段没训过的完整比赛，既做训练也做验证（当前 6 段都在训练集里，泛化无法验证）。

### P4. 训练策略

- E5.1 从 v2 best 继续训练（lr 2e-5，5 epoch）看是否只是没训够；
- E5.2 SWA / EMA 权重平均；
- E5.3 更长训练 + 余弦退火重启动。

### P5. 推理侧（最后手段，用户已明确）

- E6.1 阈值扫描（0.4/0.3）只在模型侧穷尽后启用；
- E6.2 TTA（水平翻转 + 多尺度）用于离线质检，不用于实时部署。

## 五、执行顺序与资源

1. **D1/D2/D3**（1–2 天，1 卡）→ 产出「低召回原因清单」。
2. **E1.1**（4 卡，约 6 小时）→ 与 v3-ft 对比。
3. 若 E1.1 有效：E1.3 或 E2.1；若无效：E1.2（配置即跑）。
4. **E2.1**（需先实现，半天）→ 与最好 loss 版本组合一版。
5. 每轮都固定在同一评估集上出「整体 + 分 clip」两张表。

## 六、风险与回滚

- 召回提升常伴随精度下降：以 P ≥0.95 为人工观察线，低于则回退参数（β 降到 0.7、weight 减半）。
- 难例过采样会放大标签噪声：先做 D3 标签审计。
- 所有实验独立 `output.name`，不覆盖旧 run；配置改动都进 git。

## 七、参考

- Tversky loss（Salehi et al., 2017）与 Focal-Tversky 的召回导向用法：
  [Springer 论文片段](https://link.springer.com/content/pdf/10.1038/s41598-026-54829-x.pdf)、
  [MDPI 加权 Focal Tversky](https://susy.mdpi.com/user/review/displayFile/60959758/gfnhS9qt)
- Unified Focal Loss（Yeung et al., 2022）：
  [Nature 论文](https://www.nature.com/articles/s41598-025-26480-5.pdf)
- 小目标热图检测的多尺度注意力与难例收益（ADP-Net）：
  [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0925231225020533)
- 前景/背景像素加权与难例选择（专利 CN116091853B）：
  [Google Patents](https://patents.google.com/patent/CN116091853B/en)

## 八、消融结果（2026-11-29，统一协议）

协议：数据固定（含 261127 + usable 过滤）、init_from=v2 best、15 epoch、lr 5e-5（注明除外）、
wd 2e-4、早停 5/5、best 纯合并 F1、评估跳过 usable=0、3 卡 batch11（effective 33）。

| 臂 | best TOTAL F1 | R | 结论 |
|---|---:|---:|---|
| control（wbce） | 0.9577 | 0.9323 | 基线 |
| **tversky β0.8, lr2e-5** | **0.9665** | **0.9611** | **最优** |
| tversky β0.8, lr5e-5 | 0.9657 | 0.9586 | 次优 |
| tversky β0.9 | 0.9655 | 0.9591 | β 已饱和 |
| focal α0.75 | 0.9649 | 0.9518 | 精度更好，F1 接近 |
| racketvision 25%/epoch | 0.9600 | 0.9376 | 小幅提升 + 提速 12% |
| focal + tversky | — | — | AMP 下 NaN，放弃 |

关键结论：

1. Tversky 相对 control：F1 +0.8~0.9、召回 +2.6~2.9、精度 -1.2~1.8（仍 ≥0.97）。
2. **所有臂都在第 1 轮达峰**：从 v2 best 起手时，1 个 epoch 的微调就够；后续只会漂移。
   实际部署建议用 1-epoch 微调即可。
3. lr 5e-5 与 2e-5 差异在噪声内；β 0.8→0.9 无增益。
4. focal+tversky 在 AMP 下数值不稳定（focal 梯度尖峰），需要 `amp: false` 或降 α/weight 才能试。
5. racketvision 25% 采样：指标 +0.2 F1、训练提速约 12%，可作为常规配置。

