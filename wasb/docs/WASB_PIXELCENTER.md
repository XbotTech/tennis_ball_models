# WASB 640 × 360 像素中心坐标

## 训练

从工程根目录启动。以下示例沿用上轮 4 卡、每卡 8，总 batch 32。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 .venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 --module ball_detect.engine.train_wasb --config configs/tennis/wasb_640_hardsample_pixelcenter.yaml
```

新配置基于 wasb_640_tversky_a05_b05_adaptive01_ft_hardsample.yaml，只改坐标模式和输出目录。保留 v2 best_f1.pt 的 model_ema 初始化、旧的难度分组、训练超参数和水平翻转。首次运行不要用旧权重做 --resume。断点续训时用本轮 runs/tennis/wasb_640_hardsample_pixelcenter/last.pt。

## 数据

原帧像素中心索引从 0 开始。各轴 s 为实际取整后的缩放尺寸除以原始尺寸，p 是左侧或顶部的 padding。正向 u = (x + 0.5) × s − 0.5 + p。反向 x = (u − p + 0.5) / s − 0.5。训练时先投影到输入网格，再翻转或编码到二值圆盘。

新配置读取已有缓存。旧 CSV 用建库时的等比比例和 padding 反算，再按真实尺寸投影。CSV 与 usable 列保持原样。迁移 data/tennis_640x360 时一起复制根目录的 legacy_geometry.json，里面记录了缺少 build_meta.json 的 1,613 个旧片段的原始宽高。新增缓存应写入 build_meta.json，包含 src_w、src_h、scale、pad_x、pad_y、halfpixel 和 label_geometry。当前 rebuild_512_dataset.py 已支持 --halfpixel，label_geometry 为 pixel_center 时不会二次修正。旧版建库脚本可能只记录 halfpixel=true 而没实际修正，此类文件需要核实。

## 验证和推理

新训练的 checkpoint 内含 geometry。infer_heatmap、dump_wasb_predictions 和 heatmap_eval 的 wasb_ft 路径自动读取尺寸和坐标模式。新模型不使用旧模型的横向补偿。

```bash
.venv/bin/python -m ball_detect.engine.infer_heatmap --source input.mp4 --weights runs/tennis/wasb_640_hardsample_pixelcenter/best_f1.pt --decode concomp --pred-csv outputs/pred.csv
```

无元数据的旧模型仍走原逻辑，640 模型明确传 --width 640 --height 360。仅在旧权重的 1920 × 1080 到 640 × 360 视频推理上可额外传 --legacy-x-calibration，原图 x 加 1，y 不变。其他尺寸或新映射拒绝使用这项校准。

模型导出的热图本身不包含坐标反算。独立 ONNX 或端侧部署需要由后处理采用对应的逆变换，注意区分 letterbox 和直接拉伸。独立 heatmap_eval --onnx 评测新模型须明确指定 --width 640 --height 360 --halfpixel --decode concomp。

## 回归测试

```bash
PYTHONPATH=. .venv/bin/python tests/test_wasb_pixelcenter.py -v
```
