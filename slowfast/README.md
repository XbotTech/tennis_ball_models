# SlowFast R50 六类动作与正反手

在仓库根目录执行，安装说明见[仓库首页](../README.md)。[model.py](model.py) 用 PyTorch 实现双路径骨干，可直接加载服务器的原始检查点。Fast 路径接收连续八帧，Slow 路径取索引 2 和 4。输出为六类动作 logits 以及两类正反手 logits。

## 输入与依赖

默认数据根目录为 `/mnt/data_7t/chenpeng/project/tools/tennis_ball/action_recog`。设置 `SLOWFAST_ROOT` 后，清单中的原始根路径会自动替换为新的挂载点。相对路径按清单所在目录解析。文件位置见 [common.py](common.py)。

| 相对根目录的路径 | 用途 |
| --- | --- |
| `experiments/20261224_action6_side/` | train.json、val.json、joint_camera.json、split.json、labels.json |
| `experiments/20261224_slowfast_real/cache/` | 训练及部分验证 RGB 窗口 |
| `experiments/20261224_action6_side/valdata/` | 其他验证窗口，保留指向上轮 valdata 的相对链接 |
| `experiments/20261224_action6_side/matched/` | 10 条实拍的 Joint4 击球窗口 |
| `outputs/crop64_earlyreg_20261110/01_contiguous_earlyreg/best_trained.pt` | 全模型微调的初始权重 |
| `current/models/side2_tsm4.pt` | 现用模型的 PyTorch 检查点 |
| `current/models/slowfast_action6_side.onnx` 和同目录的 `slowfast_action6_side.data` | 现用推理模型。移动时两个文件必须放在一起 |

```bash
python slowfast/check.py
python slowfast/infer.py --sample 0
```

检查会校验训练、验证、实拍缓存的帧数、形状、索引及原始初始化权重哈希，并比较一条真实窗口的 PyTorch 和 ONNX 输出。示例读取验证集第一条窗口。

## 训练

需要支持 BF16 的 CUDA GPU。以下配置对应原始四卡训练，按实际空闲设备修改 `CUDA_VISIBLE_DEVICES`。训练目录必须尚不存在。训练进程只在指定目录写入结果。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1
torchrun --standalone --nproc-per-node=4 slowfast/train.py \
  --out runs/sf --epochs 6 --batch 32 --tsm-weight 4 --side-loss-weight 2
```

- 仅有一张卡时使用 `CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 slowfast/train.py --batch 8 --out runs/single`。每卡批量和卡数共同决定全局批量，结果会变化。可追加 `--smoke` 验证两步优化和小批量评估。
- 初始化时将旧头的正反手与技术参数组合为六类，并保留正反手辅助输出。训练 6,467 个已标注击球窗口。无非击球、截击或发球分类头。损失为六类交叉熵加正反手交叉熵的加权项。
- `--tsm-weight 1 2 4` 可依次比较三种来源权重。完整比赛权重固定为 1，训练脚本归一化总权重。类别平衡指数 0.2，标签平滑 0.03，MixUp 概率 0.25。全模型使用 AdamW，骨干学习率 7e-6，分类头 6e-5，冻结 BN 运行统计。
- 每组按验证六类准确率选模，同分比较宏 F1。输出包括最优 .pt、配置、每轮记录和最优轮指标。默认组名为 side2_tsm4。多卡与硬件差异会影响重训结果。

## 评估和导出

```bash
python slowfast/evaluate.py --device cuda --checkpoint runs/sf/side2_tsm4.pt
python slowfast/export.py --checkpoint runs/sf/side2_tsm4.pt --out runs/sf/onnx
python slowfast/infer.py --model runs/sf/onnx/slowfast_action6_side.onnx --sample 0
```

省略 `--checkpoint` 使用现用检查点。评估可切换到 `--device cpu`。导出生成 ONNX 和 .data 文件，并核对双头输出。训练期间用 BF16 验证，独立评估用 FP32。

- 六类验证集有 1,983 个窗口，现用权重答对 1,547 个，准确率 78.01%。
- 实拍测试复用 Joint4 的击球及截击预测。925 个候选中有 831 个匹配到人工标注，现用权重答对 572 个，八类准确率 68.83%。只统计匹配击球，不包括漏检和误检。更换 TCN 后应重新生成这批窗口再评估组合效果。

## 自己的输入

```bash
python slowfast/infer.py --clip clip.npy
python slowfast/infer.py --frames f0.jpg f1.jpg f2.jpg f3.jpg f4.jpg f5.jpg f6.jpg f7.jpg \
  --points points.json --volley-score 0.90
```

`--clip` 读取已裁剪的 RGB uint8 数组，形状为 `[8,224,224,3]`。原始帧输入以第 4 帧为击球点，按 30 fps 取前 3 帧和后 4 帧。points.json 为对应的八个原图像素坐标对，缺失用 null。裁剪使用可见轨迹的公共包围框，向外扩 64 像素，等比例填充到 224 方形。所有点缺失时使用全图。

不传截击分数时输出六类预测和正反手概率。组合使用时，读取 TCN 输出中每个 hit 的 volley_score，作为 `--volley-score` 传入。分数达到 0.84 时用正反手头区分两类截击，其余用六类头。八类 ID 依次为正手截击、上旋、切削、平击，反手截击、上旋、切削、平击。示例中的 0.90 仅演示参数格式。
