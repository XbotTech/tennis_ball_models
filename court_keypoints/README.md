# 场地关键点 YOLO26m-pose

在仓库根目录执行下列命令，环境配置见[仓库首页](../README.md)。入口 `court` 封装数据准备、训练、评估、推理和导出；训练及导出功能完整保留。代码依赖外部 `ultralytics-main` 工程，详见下文环境变量。

## 正式模型与数据集（8x4090，2026-12-31）

| 用途 | 服务器路径 |
| --- | --- |
| Court18 正式推理 | `/mnt/data_7t/xiaoshu/code/tennis_ball_models/court_keypoints/models/court_pose_768x448_18.onnx` |
| 审核后的 18 点数据集 | `/mnt/data_7t/xiaoshu/code/tennis_ball_models/court_keypoints/data/net18_reviewed_20261228/` |
| 训练、导出和验证归档 | `/mnt/data_7t/xiaoshu/code/tennis_ball_models/court_keypoints/experiments/net18_reviewed_20261228/` |

正式 ONNX 的 SHA-256 为 `5b3dca26a4f7d097d6031d98f1a01e26b7eab09ee45335a4ea0a1d5d3637a913`。模型输入为 768×448。第 17、18 点分别为左右网柱与网带上沿的交点。详细方法见 [Court18](experiments/net18_reviewed_20261228/COURT18.md)。

训练直接读取上述数据集的 `snapshot.json` 和原图。图像位于 `images/train/`、`images/val/`，对应的逐图标注在 `annotations/train/`、`annotations/val/`。训练 678 张、验证 54 张。已转换的 YOLO 数据在 `dataset/`，其中训练集包括镜像与重复样本。`data/net18_posts/` 保留初始预标与复核记录。

## 16 点基线与历史训练数据

[本地快照和离线网带估计](NET18.md)记录旧版数据准备方法。指定 `COURT_ROOT` 为本工程的 court_keypoints 绝对路径后可使用本地旧版数据和采样计划。

默认根目录为 `/mnt/data_7t/chenpeng/project/tools/tennis_ball/court_keypoints`，也可设置 `COURT_ROOT`。旧版训练数据和实验产物保留在该根目录。以下路径相对 `COURT_ROOT`，具体定义见 [paths.py](paths.py)。

| 路径 | 用途 |
| --- | --- |
| `data/annotations/` | 网页标注 JSON 的软链接，准备快照时读取 |
| `data/images/`、`data/images_legacy/` | 网页独立图片和早期图库原图入口 |
| `data/sources/` | 来源映射、批次、划分、类别和 27 场训练视频的抽帧方式 |
| `data/snapshots/` | 按日期保存的训练快照和复验快照 |
| `models/court_best.pt`、`models/court_best.onnx` | 原版 YOLO26m-pose，输入 768×448，16 个点号。源权重为 `experiments/20261216/jobs/temporal/weights/epoch7.pt` |
| `models/court_best.source`、`models/SHA256SUMS` | 权重来源记录与校验和 |
| `models/yolo26m-pose.pt`、`models/seed38.pt` | 通用起始权重、第二阶段起始权重 |
| `experiments/20261216/` | 原实验的训练数据、抽帧池、训练记录、保留权重和原始报告 |
| `experiments/verify_20261217/` | 复验快照、预测、几何复核和推理样例 |

其他外部目录通过环境变量覆盖：

| 环境变量 | 默认路径 | 用途 |
| --- | --- | --- |
| `COURT_ROOT` | `/mnt/data_7t/chenpeng/project/tools/tennis_ball/court_keypoints` | 数据、权重、实验根目录 |
| `ULTRALYTICS_ROOT` | `/mnt/data_7t/chenpeng/project/tools/ultralytics-main` | 训练与导出使用的 ultralytics 源码 |
| `TENNIS_BALL_DATA_ROOT` | `/mnt/data_7t/chenpeng/project/tools/Tennis-Ball_data` | `ball3d_20261216` 与 `tsm_dataset_review` 视频目录 |
| `TENNIS_BALL_ROOT` | `/mnt/data_7t/chenpeng/project/tools/Tennis-Ball` | 仅评估 `old` 模型时使用 |
| `COURT_AUX_ROOT` | `/mnt/data_7t/xiaoshu/dataset/ball_data/tennis/train/racketvision` | 辅助训练图片 |
| `PY` | `/mnt/data_7t/chenpeng/miniforge3/envs/swift/bin/python` | 入口脚本解释器 |

## 检查与推理

```bash
./court_keypoints/court check
./court_keypoints/court check-training
./court_keypoints/court predict /path/to/image.jpg --device cpu --output-dir /tmp/court_result
```

`check` 校验 `models/SHA256SUMS`、772 张有效标注、43,783 个多帧样本和 969 个 YOLO 图像标签对；`check-training` 复现第二阶段采样计划并检查四个权重能否加载。`predict` 默认从源码所在的 `court_keypoints/models/court_pose_768x448_18.onnx` 加载正式模型，输出可视化图片和关键点 JSON。加 `--device 0` 可使用 CUDA。需要复测 16 点基线时显式传入 `--model court_keypoints/models/court_best.onnx`。`inference/court_retry.py` 提供独立的几何复核，不依赖 ONNX。

## 数据准备与评估

从最新网页 JSON 准备一个新实验。选择未使用的实验名，命令会在 `COURT_ROOT/experiments` 下创建单独目录，已有实验不会被覆盖。若新增图片或变化的划分无法匹配来源，先检查 `data/sources` 中的记录。

```bash
run=review_01
./court_keypoints/court prepare "$run"
./court_keypoints/court evaluate "$run" court_best
./court_keypoints/court retry "$run" court_best
```

宽度统一为 1280 像素，点号相同且距离不超过 6 像素计为命中。原实验验证结果：

| 验证分组 | 模型 F1@6 | 加几何复核 F1@6 |
|---|---:|---:|
| 41 张 TSM | 96.32% | 96.32% |
| 13 张完整比赛 | 84.64% | 86.47% |
| 全部 54 张 | 93.79% | 94.21% |

验证集参与过模型筛选，以上数字为原实验复验结果。

## 训练与导出

训练需要 CUDA 和可用的 `ultralytics-main`。GPU 号按服务器空闲情况选择。实验内的相对路径从 `COURT_ROOT/experiments/<run>` 解析。`clean` 和 `temporal` 是导出脚本约定的训练名称。第二阶段默认从原实验保存的 `models/seed38.pt` 开始；如从新权重继续，替换为本次训练选中的检查点。

```bash
root="${COURT_ROOT:-/mnt/data_7t/chenpeng/project/tools/tennis_ball/court_keypoints}"
run=train_01
gpu=0
./court_keypoints/court prepare "$run"
./court_keypoints/court fit "$run" "$gpu" clean 52
./court_keypoints/court sample "$run" tsm 4
./court_keypoints/court sample "$run" aux 4
./court_keypoints/court sample "$run" full 2
./court_keypoints/court keyframes "$run"
./court_keypoints/court extra "$run"
./court_keypoints/court audit "$run"
./court_keypoints/court video_fit "$run" "$gpu" "$root/models/seed38.pt" temporal 8 20
./court_keypoints/court export "$run" vepoch7 candidate
./court_keypoints/court evaluate "$run" candidate
./court_keypoints/court retry "$run" candidate
```

1. `prepare.py` 生成快照、YOLO 标签和 `data.yaml`。
2. `fit.py` 用固定 448×768 矩形输入的 `CourtRectTrainer` 训练第一阶段；`sample.py`、`keyframes.py`、`extra.py` 逐视频抽帧并生成多帧池，`audit.py` 输出抽样统计。
3. `video_fit.py` 以多帧池按轮次重采样训练第二阶段；`check-training` 可校验采样计划。
4. `export.py` 剥离优化器并导出固定批量 768×448、opset 17 的 ONNX，同时写入 `name.source`。`rank.py`、`pt_eval.py`、`verify.py`、`mirror.py`、`check_retry.py` 可对检查点或导出模型做分组评估。

实验目录内的 `jobs/clean`、`jobs/temporal` 保存训练输出；导出文件写入实验目录当前目录。训练写入新目录，不修改 `COURT_ROOT/models` 下的现用权重。

## 网柱上沿两点复核

[训练集与验证集 17、18 号点审核](NET_POSTS_REVIEW.md)包含 732 张原图，按网柱和网带上沿交点标注。审核只写入独立记录，不触发训练。完整的 18 点模型使用独立分支预测网柱上沿，详见[训练、导出与推理](experiments/net18_reviewed_20261228/COURT18.md)。
