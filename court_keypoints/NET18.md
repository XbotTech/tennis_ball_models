# 历史场地数据副本和网带上沿估计

以下为 16 点基线的历史说明。当前 18 点模型及训练数据见[正式模型与数据集](README.md)。

## 本地数据

8x4090 上在 court_keypoints 目录使用以下命令。环境变量只在当前 shell 生效。保留原工程的默认目录，未指定 COURT_ROOT 时原入口仍访问原共享目录。

```bash
cd /mnt/data_7t/xiaoshu/code/tennis_ball_models/court_keypoints
export COURT_ROOT="$PWD"
PY=/mnt/data_7t/chenpeng/miniforge3/envs/swift/bin/python
./court check
./court check-training
```

| 路径 | 数据内容 |
| --- | --- |
| data/current_snapshot.json | 20261216 冻结快照，以本地图片链接作为 file。原始数据目录和快照校验值见 data/provenance.json |
| data/annotations | 772 个原始有效标注 JSON，共 11,862 个人工点。未纳入待审的第 9 批 |
| data/images、data/images_legacy | 分别 572 和 200 个原图软链接 |
| data/sources、data/snapshots | 来源和采样元数据副本，20261216 与 20261217 两份快照 |
| data/data.yaml、data/dataset | 16 类 YOLO 数据。训练 875 对，验证 54 对，监控 40 对。训练集含镜像和重采样 |
| data/temporal | 674 份 frames.json，43,783 个采样计划引用的图片软链接，只包括训练视频的有效记录 |
| models、experiments/20261216 | 权重引用、实际数据目录和采样计划。未复制历史训练日志和无关实验 |
| data/net18_v2_draft | 离线结果。与训练标签分开 |

数据目录中指向本地 experiments 的链接仅作入口。标注、快照、标签、采样计划和数据配置为本机文件。图片和权重指向原共享文件，勿对链接执行原地写入。源数据需保持挂载。准备新训练时使用新实验目录。重新抽视频仍依赖原始视频库。复制时未将图库中多余的未引用帧纳入采样。

## 18 个点的含义

原 ONNX 为 16 个类别、每个框一个关键点。原 1–14 为地面点，原 15、16 为图像中网柱底点。标定器另外使用双打边线与中网地面的两个交点。两套底点的横向位置不同。为兼容 tcn/net_keypoints.py，17、18 为双打左、右边线所在横向位置上的网带上沿，顺序按图像从左到右，坐标为原图像素。它们与实际网柱顶端也有横向距离。

离线模块复用 V2 正式相机、畸变和带下垂的 129 点网带投影，再调用 TCN 的 pair 函数在 X 为 0 和 10.97 米的位置插值。只在相机解通过、顺序正确且两个点均在图内时输出。单应矩阵回退即使有可显示的网带，也不作为有效三维结果。新增的点不参与原检测器、几何筛选及相机求解，不能帮助救回相机失败的样本。

```bash
# 使用前一节设置的 PY，从 court_keypoints 目录执行，输出文件或目录需为新路径
"$PY" inference/court_net18.py data/dataset/images/val/0029_0.jpg --output /tmp/court_demo_18.json
"$PY" tests/test_net18_snapshot.py data/net18_another_run --workers 8
"$PY" tests/compare_net18.py data/net18_another_run
```

已有 V2 结果时可调用 inference.court_net18.extend(keypoints, record, (width, height))，无需再次标定。单图命令用 CPU 完整运行一次检测和标定。依赖同仓库的 tcn 和 COURT_V2_ROOT 指向的 Tennis-Ball 工程，默认 /mnt/data_7t/xiaoshu/code/Tennis-Ball。

- inference.jsonl 保存逐图预测，keypoints 保留原 16 点检测结果中的有效点，再追加可用的 17、18。net.net_points 可传给 TCN 的 net_points 字段，net.tcn_input 为两个归一化点加有效位，缺失时为五个零。
- draft.json 中 points 是原始人工点，suggested_points 仅包含网顶估计。pending 需要独立人工复核，missing 需要人工判断可见性，均不可直接作为新增真值。
- summary.json 和 comparison.json 记录覆盖与原模型对比。772 张中独立复跑线上 ONNX 的 11,883 个原检测点全部保持一致。633 张得到有效点对，491 张凑齐全部 18 点。验证集 54 张中分别为 32 张和 16 张。无独立网顶真值，不能据此报告新增点准确率。

若要相机求解前就直接提供网顶观测，建议独立审核网顶标签，固定原网络参数和统计量，以单独分支预测两个新点。分开解码并保留原 16 点路径。现有训练脚本的类别数、镜像表、时序标签和 8768 的点号范围仍为 16，不能直接使用扩展预测作为训练标签。
