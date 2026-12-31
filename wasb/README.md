# WASB 网球检测

训练工程保留数据处理、训练、逐帧验证、选模和导出。完整视频、轨迹、事件、比分和部署一致性评测在 Tennis-Ball 的 evaluation/ 运行。两边通过显式提供的模型文件和数据快照交换结果。训练无需检出应用仓库。

8x4090 上的新实验从这里启动，训练、评估和导出均以此目录为工作目录。

```bash
cd /mnt/data_7t/xiaoshu/code/tennis_ball_models/wasb
./wasb help
./wasb check
./wasb test
./wasb verify-grid
```

- `check` 用真实训练样本执行 CPU 前向和反向计算，并检查包加载位置。`test` 跑回归测试。
- `verify-grid` 在 CPU 上检查 I、J、K、L 的初始权重、训练采样、验证窗口、上下文与统计回放。预检会在 `runs/tennis/` 写入配置快照和日志，不启动四卡训练。
- `ball_detect/` 为本地 Python 包，`configs/tennis/` 为模型配置，`experiments/ijkl/` 为本次实验的调度、复评和报告脚本。旧版设计记录见 `docs/`。

## 数据与环境

本机已接好输入。代码、配置和输出目录独立，数据集、帧缓存、虚拟环境和历史权重仍由原工程提供。软链接允许写入，请将其视为只读输入。删除原工程或通过链接修改标签会影响使用方。

- `data/tennis_640x360_refine/{train,val}` 为审核后的训练集和验证集，依赖 `data/tennis_640x360` 帧缓存。
- `inputs/fullmatch_audit_1227/reviewed5/` 只包含本轮选定的五段 fullmatch，排除未审核的 `2025-07-12_191905`。
- I–L 从 `inputs/wasb_640_refine_wbce/best_center_r4.pt` 的 `model_ema` 开始微调。原工程已启动的这批仍由原调度器执行，结果可从 `inputs/previous/wasb_640_fullmatch_ftA_*/` 读取，避免重复启动。
- 在新检出目录使用 Python 3.10 和 `requirements.txt` 准备 `.venv`，RKNN Toolkit 使用单独的 `.venv-rknn`。执行下列命令重建输入链接。输入根需包含相同的 data、runs 和 tmp 布局。该命令不会创建虚拟环境或下载权重。

```bash
WASB_ROOT=/mnt/data_7t/xiaoshu/code/ball_detect ./wasb link
```

部分历史 rectifier 配置还需要外部 merged 数据、GT 和预测清单，复现前应确认它们可用。

## 新实验

新实验以 [5 入 5 出配置](configs/tennis/wasb_640_fullmatch_5in5out_nonoverlap.yaml) 为模板，初始化和训练设置与 AB 一致。复制后修改实验变量及 output.name。示例只检查配置，不启动训练。

- train.selection_metric 设为 nonoverlap_r4。对称 3、5、7 帧模型使用 metric_frames=3 和 all/concomp 时，未显式指定选优方式的新训练也默认使用此值。历史配置中显式指定的 center_r4 或 f1 仍然生效，复用旧配置创建新实验时请改用 nonoverlap_r4。断点续训若没有指定则沿用保存的选优方式。
- 验证范围沿用滑窗的有效中心帧清单。每段按时间从第一张有效帧开始，每次走 N 帧，使用全部 N 个输出。断帧、屏蔽帧和片段边界重新起组。末尾重复最后一帧补齐，补齐位置不计分。当前验证集 19,900 帧中有 640 帧无球，五帧模型共 4,088 组。三帧对照共 6,718 组。
- 非重叠全帧验证使用全部候选匹配。对每帧热图严格取大于阈值的像素，按连通域计算加权球心，不限制候选数量。任一球心距 GT ≤ 4 px 或 ≤ 2 px 时计入相应召回。每帧每档半径最多命中一次。没有候选计 FN，有候选且都超差计 FP1，无球帧只要有候选就计一次 FP2。距离和 RMSE 使用最近候选，仅用于离线计分。原始输出顺序、飞点诊断和多轨迹跟踪不使用 GT 选点。
- R@k 为命中帧数除以有球帧数，帧级 P@k 为命中帧数除以有候选的帧数。额外候选不会重复奖励同一真值。candidate_p4、candidate_p2 的分母为全部候选数，unmatched_candidates 统计未匹配的候选总数（按 4 px）。multi_frames 为多候选帧数。top1 字段记录同热图的旧口径对照。恢复旧 Top1 训练时自动重新累计选优和早停记录。
- 主指标为各分集合并的原始全帧 R@4，阈值 0.50，无投票、无插值。满足 P@4 ≥ 98% 和无球误报率 ≤ 10% 的轮次才参与选优和早停改善判断。门槛由 nonoverlap_min_precision 和 nonoverlap_max_neg_fp_rate 控制。R@4 严格提升才更新 best_nonoverlap_r4.pt。没有满足条件的轮次时不生成此文件。早停沿用配置中的最小改善量、耐心和最少轮数。
- 每轮额外执行原滑窗验证。metric_frames=3 用于历史对照，不裁掉主评估的任何真实输出。原中心帧、共识和滑窗指标及其已有检查点继续保留。后续微调和导出请使用 best_nonoverlap_r4.pt 的 model_ema。每轮 validation/epoch_NNN.json 包含选优信息、全帧总指标、分集结果和历史对照。检查点新增 val_nonoverlap、val_nonoverlap_splits，旧版 val_metrics 等字段含义不变。

```bash
cfg=configs/tennis/wasb_640_next.yaml
.venv/bin/python - "$cfg" <<'PY'
import sys, yaml
from pathlib import Path
base = Path("configs/tennis/wasb_640_fullmatch_5in5out_nonoverlap.yaml")
cfg = yaml.safe_load(base.read_text())
cfg["output"]["name"] = Path(sys.argv[1]).stem
with open(sys.argv[1], "x") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
PY
./wasb queue --dry-run "$cfg"
```

设置好实验变量后，用以下命令在指定卡上顺序运行。可依次追加多份配置。队列在前台执行，建议放在 tmux 或用户服务中。它会复查 GPU 空闲状态，遇到已启动的同名目录、已有权重或训练失败会停止。启动记录、配置、日志和权重在 `runs/tennis/<output.name>/`。

```bash
./wasb queue --gpus 0,1,2,3 "$cfg"
```

单进程训练使用 `./wasb train --config "$cfg"`。四卡断点续训使用下面的命令，先确认对应训练已停止，按实际文件名设置检查点。

```bash
run=runs/tennis/wasb_640_next
CUDA_VISIBLE_DEVICES=0,1,2,3 .venv/bin/python -m torch.distributed.run --standalone \
  --nproc-per-node=4 --module ball_detect.engine.train_wasb \
  --config "$run/config.yaml" --resume "$run/last.pt"
```

## 推理、评估和部署

新实验统一使用非重叠推理。视频可视化 `./wasb infer`、轨迹数据导出 `./wasb dump` 和 WASB 的 `./wasb eval` 默认使用 `nonoverlap`。3、5、7 帧对称模型的步长等于输出帧数。末窗重复最后一张图，仅保留真实帧的输出。遇到数字帧号断点重新分窗。5 入 3 出等非对称历史模型请显式指定 `--protocol center`。旧的 `--protocol all` 仍是重叠滑窗，仅供历史对比。

`./wasb eval` 和训练主验证共用 make_windows，以同一批可用标签为准，跳过屏蔽帧和补齐位。它们保留原三帧验证样本所覆盖的帧号，和视频推理从第一帧开始处理的范围可能不同。默认 concomp 匹配阈值以上的全部候选。视频和轨迹导出的单轨结果不能用于计算检测召回。旧版评测可以显式指定 `--top1-only`。

`scripts/eval_onnx_server.py` 按模型的时间维度分窗。已编译的 RKNN 文件需明确传入 `--frames 3` 或 `--frames 5` 等实际宽度。请按权重的坐标和输出约定指定 `--halfpixel` 和 `--already-sigmoid`。

下面用 H 的 EMA 权重演示短片推理、非重叠评估和 ONNX 导出。正式对比须统一阈值、解码方式、验证帧和补点设置。

```bash
mkdir -p outputs
H=inputs/wasb_640_refine_fullmatch_261223_ftA_motion_pos125/best_center_r4.pt
val=data/tennis_640x360_refine/val/tracknetv1
./wasb infer --weights "$H" --source "$val/game8/Clip1" --max-frames 5 --device cpu \
  --output outputs/H.mp4 --pred-csv outputs/H.csv --no-track --no-fill-gaps --consensus-radius 0
./wasb eval --model "wasb_ft:$H" --data "$val" --games 8 9 10 --decode concomp \
  --protocol nonoverlap --threshold 0.50 --skip-unusable
./wasb export --weights "$H" --output outputs/H.onnx --verify
```

H 的 ONNX 输入为三帧 RGB 张量，形状为 `1×9×360×640`。帧差在模型内部生成。浮点导出默认带 sigmoid，用此文件运行 `./wasb eval --onnx` 时加 `--width 640 --height 360 --halfpixel --normalize imagenet --already-sigmoid`。如部署端自行计算 sigmoid，导出时加 `--no-sigmoid`。

以下示例使用历史 QAT 权重。QDQ 已含量化节点，转换后还需在目标设备上验证精度、速度和前后处理。

```bash
./wasb qat-export --weights inputs/wasb_640_qat/best_f1.pt --output outputs/test_qdq.onnx --verify
./wasb rknn --onnx outputs/test_qdq.onnx --target rk3576 --output outputs/test.rknn
```

其他入口见 `./wasb calib --help`（校准样本）和 `./wasb dump --help`（预测结果）。

## 按需转换 RKNN

在工程根目录手动执行。默认目标 RK3576，使用 CPU 和 RKNN Toolkit2 执行 INT8 PTQ。训练和队列不会触发转换。

```bash
./wasb ptq runs/tennis/wasb_640_next
./wasb ptq runs/tennis/fullmatch_tuv_1229/U/model.pt --target rk3576
```

传入训练目录会读取 best_nonoverlap_r4.pt 中的 model_ema。没有达标权重时会停止。旧实验可直接传具体的浮点检查点路径。默认写入 outputs/rknn/ 下独立目录，目录名含权重摘要和目标平台。已有产物不会被覆盖，可以用 --output 指定新目录。

- 从检查点读取帧数、分辨率、归一化和时序结构。默认从对应 trainset 取 96 个连续可用窗口校准，随机种子 1230。可用 --samples 和 --seed 调整。旧权重缺少训练路径时可传 --calib，文本每行一个 float32 CHW 的 .npy 路径，内容为归一化的 RGB 序列，无额外帧差通道。相对路径以清单目录为准。缺失尺寸信息时默认 640×360，缺失归一化时默认 ImageNet。
- 常规 RGB 网络保持原通道。单帧差分支改为图外计算，数值放大 2.5 倍并调整首层对应权重。五帧时序分支改写为四维卷积。分离的双帧差及独立 motion_stem 架构不使用此快捷入口。仅需浮点验证时追加 --onnx-only。
- 工具校验 ONNX 输出与原 PyTorch EMA 的浮点偏差，然后调用已有的 ./wasb rknn 编译器。发布目录包含 wasb.onnx、wasb.rknn、manifest.json、preprocess.py、sources.txt 和 build.log。没有启动板端测速或精度评估。
- 按 manifest.json 对齐模型输入。preprocess.py 的 prepare 接收按时间顺序缩放好的 RGB uint8 帧。默认返回 NCHW 浮点输入。对于 NHWC INT8 的 RKNN 输入，传入板端查询到的 scale 和 zero_point。Q 和 U 的优化版本需要 16 个通道。输出热图已经包含 sigmoid，INT8 输出先用实际输出量化参数反量化。
