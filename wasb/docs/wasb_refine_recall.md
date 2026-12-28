# WASB 19T 召回训练与推理

> 本文记录历史实验。新任务的目录、训练和导出命令见 [WASB 使用说明](../README.md)。

运行目录为 `8x4090` 上的 `/mnt/data_7t/xiaoshu/code/ball_detect`。D 方案使用 `configs/tennis/wasb_640_refine_positive.yaml`，上一轮使用 `configs/tennis/wasb_640_refine_recall.yaml`。原始配置、旧难例表与人工审核过的 CSV 均保留。修改前代码备份在 `backups/wasb_refine_recall_L78n8Ux0`。

## 当前训练与监控

D 方案于 2026-12-23 21:23 在 GPU 0、1、2、3 启动。采用官方初始权重，WBCE 正样本系数 1.5，负样本系数 1，不启用 Tversky 和难例采样。沿用上一轮末版配置的四卡验证、快速输入、优化器、学习率、增强、采样和选模条件。原有正样本配置已备份至 `backups/wasb_d_1223_wbce/positive_prior.yaml`。上一轮 Tversky 结果在 `runs/tennis/wasb_640_refine_official`，其第 10 轮最佳权重与 Tennis-Ball 同列为对照。

```bash
R=runs/tennis/wasb_640_refine_positive
systemctl --user status wasb-positive-1223.service wasb-d-hourly-1223.service --no-pager
cat "$R/status.json"
tail -n 12 "$R/train.log"
cat "$R/reports/latest.md"
```

训练期间每小时第 45 分钟写入对比报告，退出时再写一次。Tennis-Ball 对照权重为 `wasb_640_official_adamw40/best_f1.pt` 的 EMA。按同一版验证集、中间帧、阈值 0.5 比较，双侧补点结果单列。训练用的官方初始权重与评估对照权重不同。

## 训练输入与难例表

使用 `data/tennis_640x360_refine`。保留原有的 261127 五段训练范围。训练跳过不可用窗口以及 751 个帧号不连续的窗口，保留 100,561 个窗口。没有删除帧文件。frames 仍依赖 `data/tennis_640x360` 缓存。

从 `tmp/weights/wasb_tennis_best.pth.tar` 的 `model_state_dict` 严格加载 428 个张量，从第 1 轮开始。关闭难例评分、难例采样和额外的按轮采样。已有评分表保留。四卡 DistributedSampler 每轮洗牌，丢弃末尾不足整批的样本，每轮执行 3,142 步，实际使用 100,544 个窗口。

## 选模与续训

4 卡，每卡 8 个窗口，AdamW 学习率 0.0005，最多 40 轮。D 方案只使用正项加权 WBCE。上一轮采用 WBCE 和局部 33×33 Tversky，α=0.3，β=0.7，adaptive_ratio=0.5。验证损失关闭翻转与颜色增强，使用非 EMA 权重。评估使用 EMA，输出 all、原始中间帧、双侧一致补点三套指标，尚未经过跟踪和插值。

- `best_center_r4.pt` 优先选用。中间帧精确率 ≥98%、无球误报率 ≤10% 时，按 R@4 选择。未达到约束时不生成此文件。早停同样看达标的 R@4，最少 20 轮，耐心 10 轮，最小增量 0.001。
- R@4 = TP / (TP + FP1 + FN)。R@2 也以全部有球帧为分母。旧版 R、best_f1.pt 和 best_r.pt 保留，便于对照。所有半径以 640×360 网格为单位。
- `last.pt` 保存最近评估轮的训练状态，包括 EMA 更新数、浮点 BN 统计、优化器、AMP 缩放器和各进程随机状态。续训使用同一配置和卡数，通过训练入口的 `--resume` 参数指向该文件。

## 四卡验证和性能核验

上一轮从第 4 轮启用 `train.fast_input`，按通道连续存储进行颜色增强和归一化。训练数据、标签、抽样顺序、批大小、worker 数和随机数消耗保持原样。

D 方案从第 1 轮使用四卡验证和快速输入。上一轮从第 3 轮开始采用四卡验证。每卡训练和验证 batch 均为 8。上一轮使用批量计算的局部 Tversky。进程启动前设置 `NUMPY_MADVISE_HUGEPAGE=0`，仅对本任务生效。训练阶段继续使用原 AMP 与 cuDNN 设置。验证阶段固定 cuDNN 算法，关闭 benchmark，退出验证后恢复。

- `train.val_every: 1` 保留每轮全量 EMA 评估。原始模型的诊断损失由 `train.val_loss_every: 5` 控制，第 5、10 等轮和计划最后一轮计算，其他轮为 None。选模和早停继续使用每轮的中间帧指标。
- `train.parallel_eval: true` 使用与单卡相同的完整 batch 分片，不补齐、不丢弃尾批。rank 0 向其他卡临时模型广播 EMA 和全部 BN 状态。各卡按相同计算顺序完成前向。只在同批内复用已经解码和变换的图像。单连通域用外接矩形加速，多连通域沿用全图标号和同分排序。
- rank 0 收集紧凑的预测记录，逐窗口检查样本编号、片段、帧序、通道、可用标记、标签与有限数值。全体结果按原顺序计算 fly、center、consensus。校验未通过则中止该轮，保留上次成功写入的 last.pt。
- `train.eval_counts` 绑定本次复核集，预计 20,570 个窗口，59,700 条有效输出，19,900 个有效中心帧，其中 640 个无球。变更数据集或帧筛选逻辑后应独立核实并更新计数。上述数值只适用于当前配置。
- 同环境单卡对照使用相同配置、相同权重、相同的 eval_batch 和 `parallel_eval: true`，启动时不使用 torchrun。单卡自动走原始评估代码，同时保持相同的确定性 cuDNN 设置。旧版 benchmark 模式的边界预测可能因算子选择不同而有微小差异。

### 首轮权重回放

冻结权重和核验文件在 `backups/wasb_speed_1223_b1`。单卡使用改动前的评估函数，四卡使用新实现。两边同时固定验证 cuDNN 设置。四卡额外向非主卡注入错误的首层权重和 BN 均值，广播后检查全部状态与冻结权重一致。本次单卡 382.25 秒，四卡 125.17 秒。共享负载会影响计时。独立回放均不包含原始权重验证损失和写检查点的时间。

从工程根目录执行下列命令可复核保存的逐帧数据，不占用 GPU。compare.py 只读取本次自己生成的可信本地结果。

```bash
export Z=backups/wasb_speed_1223_b1
.venv/bin/python "$Z/compare.py"
export F=runs/tennis/wasb_640_refine_official
.venv/bin/python "$Z/basecompare.py"
```

新的回放请使用单独目录保存结果。始终用同一套 frozen.pt 运行单卡与四卡，避免读取训练中滚动覆盖的 last.pt。

## 视频推理

新权重默认带有一致性半径 4。若中心通道未出点，检验前、后窗口对同一实际帧的两次预测。两个点相距不超过 4 个模型像素时，选择热图峰值更高的那路。只补空位，保留已有候选。按原图坐标送入现有跟踪器。额外等待一帧，复用已有前向结果。该功能接入 Python 中间帧 concomp 视频推理，未修改独立的端侧引擎。旧权重默认关闭，可显式传 `--consensus-radius 4`。关闭用 `--consensus-radius 0`。

```bash
R=runs/tennis/wasb_640_refine_official
.venv/bin/python -m ball_detect.engine.infer_heatmap \
  --weights "$R/best_center_r4.pt" --source input.mp4 \
  --output "$R/preview.mp4" --pred-csv "$R/preview.csv" \
  --protocol center --decode concomp --consensus-radius 4
```

纯检测评估可额外使用 `--no-track --no-fill-gaps`。同一个权重已有原始 center 与 consensus 指标可对照。

## 对照配置与测试

已运行 Tversky 和正样本加权 WBCE 两组。其他配置尚未排队。对照实验前需对齐初始权重、采样和学习率。

|配置文件名|损失|
|---|---|
|wasb_640_refine_wbce.yaml|纯 WBCE|
|wasb_640_refine_dice.yaml|WBCE + 局部 Tversky 0.5/0.5|
|wasb_640_refine_recall.yaml|主配置，WBCE + 局部 Tversky 0.3/0.7|
|wasb_640_refine_positive.yaml|WBCE 的正项系数 1.5|

测试覆盖工程已有测试和新增回归检查，41 个入口中 40 个实际执行通过，TrackNetV4 外部权重缺失的一项跳过。使用 CPU 小样本验证训练、恢复和四进程 Gloo 流程。正式四卡 CUDA/NCCL 训练已启动。全量旧预测回放中双侧补点使 R@4 从 92.60% 到 93.42%，新增 158 个正确点、5 个定位超差和 6 个无球误报。该结果属于旧实验权重，不能代替本次新权重评估。
