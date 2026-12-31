# 18 点网球场地模型 · 2026-12-28

本目录提供 18 点模型的训练、导出、推理和验证代码。权重与数据保存在服务器上，Git 只分发源码和说明。输入维持 768 × 448。17 和 18 分别为左、右网柱与网带上沿的交点。历史 TCN 使用的双打边线处网带参考点定义不同，接入前要核对坐标定义。

## 数据

使用 data/net18_reviewed_20261228/snapshot.json 和原图软链接。732 份审核记录经 train/materialize_posts.py 默认审核导出，678 张训练图含 1,345 个可见新增点，54 张验证图含 105 个可见新增点。14 个不可见点不产生正样本。0257 的 15 号点沿用修正值。没有把 40 张监控图用于训练。训练和验证集没有相同文件哈希的图片。

审核值位于 snapshot.json 的 points 和 annotations 目录。manifest.json 保存原来的预标信息和审核索引。审核标记和点位哈希见 audit.json。YOLO 格式含训练 875 份和验证 54 份，含镜像与重复样本，镜像时交换左右点号。本次分支训练直接读取原始图片和审核快照，在线做镜像换号、旋转、缩放、平移和颜色增强。

## 模型

固定原 YOLO26m-pose 的参数和批归一化统计量。复用第 2、4、16、19 层特征，在单次前向中增加一个 344,454 参数的分支。以每 4 像素一个网格的热图分别定位左右网柱上沿，使用局部偏移量细化位置。损失为带权热图二元交叉熵加 5 倍平滑 L1 偏移损失。训练 44 轮，AdamW，最大学习率 0.002，批量 24，随机种子 426。对指数移动平均权重按 F1@6 + 0.3 × F1@3 + 0.1 × F1@10 − 0.006 × 中位误差选取第 21 轮。验证集参与选轮，指标仅代表这批数据。

- court18.onnx 和 court18.torchscript.pt 均为完整模型。后者使用 torch.jit.load 加载。trial/best.pt 仅包含新增分支参数和训练信息。
- 输入 images 是 RGB FP32 [1,3,448,768]，沿用原等比例缩放、填充值 114 和除以 255 的处理。
- 输出 output0 [1,300,9] 保留旧 16 点所有候选，先走原解码与几何补点。net18_posts [1,2,9] 单独解码，列依次是参考框四坐标、热图峰值、类别 16 或 17、模型输入中的 x 和 y、占位值 1。取峰值大于 0.25 且还原后在画面内的点。峰值与旧分类分数含义不同。
- 新增两点不会参与前 16 点的几何补点或竞争候选名额。`court predict` 和 `predict18.py` 均可读取双输出。正式推理使用 `court_keypoints/models/court_pose_768x448_18.onnx`。

## 运行

在 8x4090 的本目录中执行。CPU 推理可去掉 --gpu 参数。下列推理命令默认读取正式模型。测试当前实验刚导出的候选时加 `--model ./court18.onnx`。`smoke18.py` 和 `validate18.py` 固定检查当前工作目录的导出文件。

```bash
export M=/mnt/data_7t/xiaoshu/code/tennis_ball_models/court_keypoints
export COURT_ROOT=$M Y=$M/data/net18_reviewed_20261228
export P=/mnt/data_7t/chenpeng/miniforge3/envs/swift/bin/python
export PYTHONPATH=$M:$M/inference:/mnt/data_7t/chenpeng/project/tools/ultralytics-main
export CUDA_VISIBLE_DEVICES=6 YOLO_OFFLINE=true
cd "$M/experiments/net18_reviewed_20261228"
if [ -f SHA256SUMS ]; then sha256sum -c SHA256SUMS; fi
"$P" predict18.py "$Y/images/val/0029.png" --gpu
```

复训可把本目录的 Python 脚本复制到 experiments 下新的实验目录，在新目录依次执行 train18.py trial 426 44 与 export18.py trial/best.pt。audit18.py 读取服务器审核存储，依赖 M、Y 和 B。validate18.py 依赖原线上文件 T 及历史样本 D，分别为 /mnt/data_7t/xiaoshu/code/Tennis-Ball 和其 outputs/court_calibration_v2 子目录。执行前设置 B=/mnt/data_7t/chenpeng/project/tools/Tennis-Ball_data。各项产物均在当前实验目录中生成。

## 验证

按画面宽度归一到 1280 像素，点号相同且距离不超过 6 像素算命中。54 张验证图前 16 点 F1@6 均为 93.79%。新旧 ONNX 在 54 张验证图、40 张监控图、342 张历史抽帧和 162 张合成图上逐元素比较，598 份原分支输出完全一致。CPU 另测 54 张验证图完全一致。后两组只作回归检查。

新增点命中 103 / 105，F1@6 为 98.56%。17 号点 50 / 52，18 号点 53 / 53。0173 左侧低置信度未输出，0290 左侧偏到球员附近，归一化误差 54.69 像素。两张图都存在遮挡。3 个不可见点均未误报。完整测评在 validation.json、predictions.json 和 check.log 中。

在同一 RTX 4090 上交替调用 ONNX Runtime CUDA，去除前十张后统计单图推理中位耗时。原模型 5.57 ms，候选模型 6.43 ms。包含输入输出传输，未含图片解码、预处理及场地标定后处理。
