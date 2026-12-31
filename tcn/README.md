# Joint4 合并 TCN

在[仓库根目录](../README.md)执行。离线推理默认使用 P0（Review76 主干与原版 wider_1232 下网头）。训练和原任务评估仍以 `paths.CURRENT` 指定的六通道 A_G.onnx 为基准。仓库只分发代码和说明，权重由服务器提供。

## 正式模型与数据集（8x4090，2026-12-31）

| 用途 | 服务器路径 |
| --- | --- |
| P0 正式推理 | `/mnt/data_7t/xiaoshu/code/tennis_ball_models/tcn/models/joint4_net.onnx` |
| Review76 数据集 | `/mnt/data_7t/xiaoshu/code/tennis_ball_models/tcn/data/review76/` |
| P0 实验归档 | `/mnt/data_7t/xiaoshu/code/tennis_ball_models/tcn/runs/20261231_net_finetune/p0/model_1232/` |

正式 ONNX 的 SHA-256 为 `42df33d67963cbf93e1796f2eba8e016ead3c9c1c839e001c1eb48b42999eb2d`。默认权重按源码位置解析为 `tcn/models/joint4_net.onnx`。在其他环境可通过 `TCN_EVENT_MODEL` 指定已下载的同版本 ONNX，也可用 `--model` 覆盖。文件缺失时命令会明确报错。显式指定原版 A_G.onnx 时仍按原接口输出。

## 快速验证与推理

原始训练与 `--example` 示例的默认数据根目录为 `/mnt/data_7t/chenpeng/project/tools/tennis_ball/action_recog_tcn`。挂载到其他位置时设置 `TCN_ROOT`。检查命令会读取外部文件、核验训练、验证和测试划分，校验 Joint3 哈希并执行 CPU 前向。

```bash
python tcn/check.py
python tcn/infer.py --example --out example_joint4.json
python tcn/infer.py --input track.json --out prediction.json
python tcn/infer.py --input track.json --model /path/to/models/A_G.onnx --out original.json
```

track.json 为一个对象，单段视频中应保持同一机位。传入以下字段。

| 字段 | 格式 |
| --- | --- |
| `fps` | 30，其他帧率请先按时间戳重采样 |
| `size` | 图像宽、高组成的数组，单位像素 |
| `points` | 按帧排列的球心像素坐标对，缺失帧用 null 占位 |
| `corners` | 可选。双打外线四角的像素坐标对，顺序为近左、近右、远右、远左。允许投影点超出画面 |
| `net_points` | 17、18 号网柱上沿的像素坐标，按左、右排列，形状为 `[2,2]` |
| `net_feet` | 15、16 号网柱底部的像素坐标，顺序同上 |
| `observed` | 可选。逐帧 0/1 数组，原始检测为 1，缺失及补点为 0。省略时视所有有效球心为实测 |

固定机位只传一组场地和球网点，程序自动广播到各帧。P0 也接受逐帧的 `corners[N,4,2]`、`net_points[N,2,2]` 和 `net_feet[N,2,2]`。某帧没有网点时可在该帧填写 null。没有网顶坐标时使用无效标记，仍会运行下网头。连续至少 10 帧仅有补点时，仅屏蔽下网分支的可见性输入。

P0 的附加输入为 `net_points[B,256,9]` 和 `net_vis_gate[B,256]`。从 `scores` 第七通道独立取峰，阈值 0.85，结果在 `net_faults` 数组中。没有下网事件时返回空数组。原击球和落地仍在 `events` 中。擦网过网为实验分支，不作为下网输出。

主干输入为 `[B,256,13]`，依次为归一化球心、位移、八个场地坐标和可见性。离线按 16 帧步长进行加权融合。输出 events 包含击球和落地帧，击球带 volley_score 和 is_volley。rallies 为从零开始的闭区间。提供有效标定时才输出逐帧 xyz_m，顺序为从左向右、从远端到底线近端、离地高度，单位为米。回合外的密集输出不宜作为有效球路。该接口使用离线窗口，分批实时提交时序可能略有差异。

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
| `20261230_223127_isolate_UI4A/candidate/A_G.onnx` | 原始训练与评估基准 |
| `20261230_confirm76_8CGe/` | rect 下的划分、窗口、标签与增强数据，另有下网标签、测试窗口和索引、导出用 tcn76/A_G.onnx |
| `20261230_214914_fulljoint_lWit/` | A_G.onnx 提供重拟合评分树，corrected30.json 提供修正后的测试标注 |
| `20261222_joint3d/` | 训练和验证窗口索引、几何评估分组 |
| `20261223_luna_joint_review/` | review044/joint3/A_G.onnx 与 review046/clip.npz |
| `20261223_scratch/` | 干净、扰动和观测窗口 |
| `20261223_kinetic/` | 生成深度监督用的原始窗口 |
| `20261223_ballistic/stable_4200.pt` | 生成深度监督的冻结网络 |

## Review76 下网数据

本地数据统一放在仓库的 `tcn/data/` 下。Review76 快照位于 `tcn/data/review76/`，其中 `official/` 保存模型及训练、验证输入，`source/` 保存源标注，`tracks/` 保存同步轨迹与标定数据。原视频和图像通过软链接引用。

以下路径相对 `tcn/data/review76/`。

| 文件或目录 | 用途 |
| --- | --- |
| `split.json`、`manifest.json` | 按视频 ID 读取训练、验证和额外实拍划分及媒体路径 |
| `train_faults.json`、`val_faults.json` | 合并复核记录后的下网事件，训练 424 条、验证 115 条。直接下网召回率采用其中 80 条验证正例 |
| `official/experiments/20261230_confirm76_8CGe/rect/` | `train_input.npy`、`val_input.npy`、`train_aug.npz` 和监督信息 |
| `official/experiments/20261222_joint3d/` | `train_index.json`、`val_index.json`，用于将模型窗口映射回视频帧 |
| `official/experiments/20261230_223127_isolate_UI4A/candidate/A_G.onnx` | P0 使用的冻结主干，单独加载时不输出下网 |
| `tracks/`、`ball_override.json` | 球心观测、场地四角、球网四点和人工球心修正 |

P0 直接复用 `tcn/runs/net_precision_r34/wider/model_1232/net_fault.pt` 的下网头，未用新增正例微调该头。复现实验还需要历史复核数据 `tcn/data/net_dynamic_r34/` 和 `tcn/runs/20261231_net/` 的训练缓存。导出的三类 ONNX 原件为 `tcn/runs/20261231_net_finetune/p0/model_1232/joint4_net3.onnx`。

服务器上的 Review76 实验从 `tcn/` 目录启动，在当前终端设置 `export TCN_ROOT="$PWD/data/review76/official"`。实验脚本和输出分别保存在本地 `tcn/experiments/` 和 `tcn/runs/`，不随 Git 分发。下文的历史实验使用各自的数据版本。

## 冻结 Joint4 的下网实验（历史版本）

实验文件保存在本机 tcn/runs 下。该阶段冻结原始模型。只更新独立 NetFaultHead 的权重，读取四个冻结的 TCN 分支在事件卷积前的特征，原始和镜像批次取平均，结合轨迹和冻结的三维预测。输出 scores 的第 7 通道为首次下网触网帧的分数。额外事件单独记录在 net_faults 中，旧 events 与 rallies 不回写。默认阈值为 0.85。全视频滑窗融合后对下网分数独立取峰，峰间至少相隔 10 帧。在已有的网面空间筛选之后，按时间顺序将相邻下网峰两两配对。两峰间隔不超过 15 帧（30 fps 下为 0.5 秒）且区间内下网分数最低值不小于 0.5 时，保留第二峰的帧号、原始分数及该帧的上下文。已合并的峰不再参与下一对。

正式推理只对 `net_faults` 做回合筛选。保留回合起止帧内的全部合并结果。若从最后一次击球帧到回合结束帧（含两端）没有下网峰，再保留结束后第 1 到第 30 帧内的候选。末拍前的峰不阻止延长。没有击球记录的回合从起点判断，未检出回合则不报下网。延长不修改回合边界，原回合外的下网记录仍保留原始帧号和分数，`hit_frame`、`p3_start`、`p3_end` 仍为 null。动态场角推理复用同一逻辑。`--keep-duplicates` 只跳过去重。单独分析全片峰值时可调用 `decode_net_faults` 并省略 `events`。

- 无网带点的版本为 runs/netfault_v1/model/joint4_net_fault.onnx。
- 两个上沿点的版本为 runs/netfault_1718/model/joint4_net_fault.onnx。输入 tracks 仍为 [B,256,13]。额外的 net_points 为 [B,5]，依次为 17x、17y、18x、18y、有效位。坐标按图像宽高归一化。无可靠标定时传入全零。infer.py 的输入 JSON 可选 net_points 字段，格式为两个按左右排列的原图像素坐标对，省略时自动传零。
- 15、16 采用网底与双打边线的标定交点。17、18 取同一横向位置的网带上沿。net_keypoints.py 从已有 V2 标定的成对投影采样取出这两组点。没有给 16 点场地检测器重新训练或新增输出。241 条视频有估计值，86 条缺失，模型接口不接收曲线或中心点。
- net_contact.py 保留擦网过网的语义和未来分支接口。当前仅 4 条擦网过网，均无首次触网帧。没有训练或导出该分支。未下网仅约束下网分数，无法推出从未触网。发球重发不属于该模型的分类目标。

该版本下网数据为 `tcn/data/net_1229`。原始 `tcn/data/net_1228` 及原模型评估保持不变。首次触网后未过网计下网，落地先于触网、同帧和晚于触网均有效。以人工首次触网帧为正例，after_bounce 仅描述先后顺序。落地帧优先采用人工修正，未修正时沿用原落地。训练和验证按视频隔离。审核版本 578 包含训练 343 个正例与 845 个负例，验证 79 个正例与 318 个负例。负例中按约定视作未下网的训练预标 829 条，验证预标 313 条。其余未知帧不计算损失。首次触网正例使用高斯平滑。训练内部校准只作对照，推理固定采用 0.85。以下命令从仓库根目录运行，新实验需指定未使用的路径。

```bash
python tcn/netfault_features.py --out tcn/runs/new_trial/features
python tcn/train_netfault.py --features tcn/runs/new_trial/features --out tcn/runs/new_trial/model --with-net
python tcn/export_netfault.py --run tcn/runs/new_trial/model --cuda
python tcn/evaluate_netfault.py --run tcn/runs/new_trial/model --cuda
python tcn/infer.py --model tcn/runs/netfault_1718/model/joint4_net_fault.onnx --input tcn/runs/netfault_1718/example.json --out tcn/runs/new_trial/result.json
```

去掉 --with-net 可训练不使用上沿点的版本。模型只在本工程推理脚本中适配。外部使用者若固定依赖六通道形状，需要先调整接口。

### 全片独立取峰复测

用 54 条验证视频的 20,674 个窗口融合后的分数重新解码。原六个通道和模型权重保持不变。下表采用 ±5 帧一对一匹配，已知区间包括按约定使用的预标负例。未判定区间不计入误报和精确率。

| 阈值 0.85 | 无上沿点 | 两个上沿点 |
|---|---:|---:|
| 全片命中 / 69 | 58 | 56 |
| 召回率 | 84.06% | 81.16% |
| 已知区间误报 | 31 | 24 |
| 未判定区间预测 | 8215 | 8789 |
| 全片候选总数 | 8304 | 8869 |

模型主要在回合末拍附近接受监督。回合外输出是候选，不能据此直接统计失分。复测结果在 runs/independent_085 下，before 保存修改前的模型。原训练目录内的 metrics.json 和历史 val_replay.json 记录当时使用的阈值和解码方式。独立实拍没有参与拟合或选阈值。


Web 整场回放和下网业务规则复核在应用工程离线运行。训练读取本地特征和审核数据。net_1228 的视频预览从 source/library_video 与审核目录的 media 读取。
