# Joint4 合并 TCN

在[仓库根目录](../README.md)执行。部署时配套使用 Tennis-Ball 的 `dev_web` 分支提交 `317a3cf` 中的 `models/A_G.onnx` 和 `models/p3b.py`。前者含时序预测、同侧出画回球修正和回合评分树，后者负责解码和同类事件去重。公开仓库只包含代码和服务器路径。

## 快速验证与推理

默认数据根目录为 `/mnt/data_7t/chenpeng/project/tools/tennis_ball/action_recog_tcn`。挂载到其他位置时设置 `TCN_ROOT`。检查命令会读取外部文件、核验训练、验证和测试划分，校验 Joint3 哈希并执行 CPU 前向。

```bash
python tcn/check.py
python tcn/infer.py --example --out example_joint4.json
python tcn/infer.py --input track.json --model /path/to/models/A_G.onnx --out prediction.json
```

track.json 为一个对象，单段视频中应保持同一机位。传入以下字段。

| 字段 | 格式 |
| --- | --- |
| `fps` | 30，其他帧率请先按时间戳重采样 |
| `size` | 图像宽、高组成的数组，单位像素 |
| `points` | 按帧排列的球心像素坐标对，缺失帧用 null 占位 |
| `corners` | 可选。双打外线四角的像素坐标对，顺序为近左、近右、远右、远左。允许投影点超出画面 |

模型输入为 `[B,256,13]`，依次为归一化球心、位移、八个场地坐标和可见性。离线按 16 帧步长进行加权融合。输出 events 包含击球和落地帧，击球带 volley_score 和 is_volley。rallies 为从零开始的闭区间。提供有效标定时才输出逐帧 xyz_m，顺序为从左向右、从远端到底线近端、离地高度，单位为米。回合外的密集输出不宜作为有效球路。该接口使用离线窗口，分批实时提交时序可能略有差异。

## 训练与导出

每次指定新的输出目录。训练需要 CUDA，先选择空闲 GPU。

```bash
python tcn/train.py --out runs/fit
python tcn/evaluate.py --cuda --split val --model runs/fit/release/A_G.onnx
```

1. 冻结 Joint3，在审核后的训练窗口重建特征和遮挡增强。训练网前修正 1,650 步、深度修正 850 步，生成中间模型 `joint4/A_G.onnx`。
2. 对训练窗口推理，用击球、落地、边界、截击、回合内状态和下网标签训练时序分支 2,400 步。仅在下网与落地、回合结束等证据同时满足条件时加强相应预测。
3. `continuity.py` 处理球从画面同一侧离开又返回时的回合连续性。`release.py` 对前三组评分树按原版 88% 和重新拟合版 12% 融合并校准，第四组保留原版。此步骤读取固定评分树，未重新拟合树或微调 Joint3 主干。最终文件为 `runs/fit/release/A_G.onnx`。

只需复现本次发布文件时，直接使用已保存的时序模型和评分树。重新训练可能因 GPU 和依赖版本产生数值差异。

```bash
python tcn/release.py --out runs/release
sha256sum runs/release/A_G.onnx
```

服务器导出 SHA-256 为 `2f0e250805e3e2eb1bc1bf380309de030edf4a24a726cce518497daba75929f6`。

## 评估

```bash
python tcn/evaluate.py --cuda --split val
python tcn/evaluate.py --cuda --split test
```

默认使用发布权重。省略 `--cuda` 可用 CPU。可加 `--geometry` 评估独立几何窗口。击球与落地各自在 ±5 帧内一一匹配，事件合计两者的计数。截击在匹配击球中统计。回合要求起止各在 ±30 帧内。下表为按全组计数汇总的 F1。

| 数据 | 窗口 | 击球 | 落地 | 事件 | 截击 | 回合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 验证 54 条 | 20,674 | 92.10% | 89.90% | 91.05% | 78.29% | 71.21% |
| 实拍测试 12 条 | 16,429 | 91.03% | 91.16% | 91.09% | 82.26% | 82.71% |

## 服务器只读输入

以下目录相对 `TCN_ROOT/experiments`，详见 [paths.py](paths.py)。

| 路径 | 用途 |
| --- | --- |
| `20261230_223127_isolate_UI4A/candidate/A_G.onnx` | 默认推理和评估模型 |
| `20261230_confirm76_8CGe/` | rect 下的划分、窗口、标签与增强数据，另有下网标签、测试窗口和索引、导出用 tcn76/A_G.onnx |
| `20261230_214914_fulljoint_lWit/` | A_G.onnx 提供重拟合评分树，corrected30.json 提供修正后的测试标注 |
| `20261222_joint3d/` | 训练和验证窗口索引、几何评估分组 |
| `20261223_luna_joint_review/` | review044/joint3/A_G.onnx 与 review046/clip.npz |
| `20261223_scratch/` | 干净、扰动和观测窗口 |
| `20261223_kinetic/` | 生成深度监督用的原始窗口 |
| `20261223_ballistic/stable_4200.pt` | 生成深度监督的冻结网络 |
