# WASB 网球检测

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

按需复制一份现有 YAML，修改实验变量和 `output.name`，保留 `output.project: runs/tennis`。下面用 I 作为配置模板，只检查新任务，不启动训练。

```bash
cfg=configs/tennis/wasb_640_next.yaml
.venv/bin/python - "$cfg" <<'PY'
import sys, yaml
from pathlib import Path
base = Path("configs/tennis/wasb_640_fullmatch_ftA_I_negpeak.yaml")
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

下面用 H 的 EMA 权重演示验证集短片推理、中心帧评估和 ONNX 导出。正式对比须统一阈值、解码方式、验证帧和补点设置。五帧推理仅检查流程。

```bash
mkdir -p outputs
H=inputs/wasb_640_refine_fullmatch_261223_ftA_motion_pos125/best_center_r4.pt
val=data/tennis_640x360_refine/val/tracknetv1
./wasb infer --weights "$H" --source "$val/game8/Clip1" --max-frames 5 --device cpu \
  --output outputs/H.mp4 --pred-csv outputs/H.csv --no-track --no-fill-gaps --consensus-radius 0
./wasb eval --model "wasb_ft:$H" --data "$val" --games 8 9 10 --decode concomp \
  --protocol center --threshold 0.50 --skip-unusable
./wasb export --weights "$H" --output outputs/H.onnx --verify
```

H 的 ONNX 输入为三帧 RGB 张量，形状为 `1×9×360×640`。帧差在模型内部生成。浮点导出默认带 sigmoid，用此文件运行 `./wasb eval --onnx` 时加 `--width 640 --height 360 --halfpixel --normalize imagenet --already-sigmoid`。如部署端自行计算 sigmoid，导出时加 `--no-sigmoid`。

以下示例使用历史 QAT 权重。QDQ 已含量化节点，转换后还需在目标设备上验证精度、速度和前后处理。

```bash
./wasb qat-export --weights inputs/wasb_640_qat/best_f1.pt --output outputs/test_qdq.onnx --verify
./wasb rknn --onnx outputs/test_qdq.onnx --target rk3576 --output outputs/test.rknn
```

其他入口见 `./wasb calib --help`（校准样本）和 `./wasb dump --help`（预测结果）。
