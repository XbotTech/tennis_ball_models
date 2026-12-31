# Tennis Ball Models

训练工程保留数据处理、训练、逐帧验证、选模和导出。完整视频、轨迹、事件、比分和部署一致性评测在 Tennis-Ball 的 evaluation/ 运行。两边通过显式提供的模型文件和数据快照交换结果。训练无需检出应用仓库。

在仓库根目录运行 python check_isolation.py 检查训练脚本、实验脚本、配置和软链接。脚本跳过历史 runs 产物与临时目录。发现应用模块导入或跨工程链接时返回非零状态。

这个仓库提供四套可独立运行的网球模型代码。训练、推理、评估和 ONNX 导出均从本仓库执行。数据、初始化权重、部署权重和实验结果留在原服务器。

| 模型 | 输入 | 输出 | 入口 |
| --- | --- | --- | --- |
| Joint4 合并 TCN | 30 fps 球心轨迹、可见性、场地四角和球网四点 | 击球、落地、回合、截击、下网和三维轨迹 | [TCN 使用说明](tcn/README.md) |
| SlowFast R50 | 击球附近连续 8 帧的 RGB 裁剪 | 六类技术动作及正反手。结合 TCN 的截击分数可得到八类动作 | [SlowFast 使用说明](slowfast/README.md) |
| Court keypoints YOLO26m-pose | 768×448 球场图像 | 默认 18 点（含左右网柱上沿），兼容原 16 点模型 | [Court keypoints 使用说明](court_keypoints/README.md) |
| WASB HRNet 热力图 | 连续 3 帧 640×360 RGB 图像 | 每帧网球热力图及球心位置 | [WASB 使用说明](wasb/README.md) |

## 正式模型与数据集（8x4090，2026-12-31）

服务器工作目录为 `/mnt/data_7t/xiaoshu/code/tennis_ball_models`。直接推理使用下表的 ONNX。Git 只分发代码和说明，克隆后需要将相应权重放到仓库内同名的 `models/` 路径。运行自己的输入无需复制训练集。

| 模块 | 正式 ONNX 绝对路径 | 当前数据集绝对路径 |
| --- | --- | --- |
| [TCN P0](tcn/README.md) | `/mnt/data_7t/xiaoshu/code/tennis_ball_models/tcn/models/joint4_net.onnx` | `/mnt/data_7t/xiaoshu/code/tennis_ball_models/tcn/data/review76/` |
| [场地 Court18](court_keypoints/README.md) | `/mnt/data_7t/xiaoshu/code/tennis_ball_models/court_keypoints/models/court_pose_768x448_18.onnx` | `/mnt/data_7t/xiaoshu/code/tennis_ball_models/court_keypoints/data/net18_reviewed_20261228/` |

- **TCN** 先看 `split.json` 和 `manifest.json`。训练 273 条视频，验证 54 条。下网标注见 `train_faults.json` 和 `val_faults.json`。训练窗口与旧头来源见 [Review76 数据说明](tcn/README.md#review76-下网数据)。
- **场地** 先看 `snapshot.json`。训练 678 张、验证 54 张。图像与标注按 `train` 和 `val` 分目录存放。另有 40 张监控图，仅作回归检查。
- **版本管理** 实验原件保留在 `tcn/runs/` 和 `court_keypoints/experiments/`。正式 ONNX 为独立文件。网页服务在 `models/weights/` 下使用同名部署副本。更新离线文件不会自动发布到网页。

## 首次运行

在有数据读取权限的 Linux 机器上执行。以下命令使用原服务器的 Python 3.12 环境。新机器可使用 Python 3.12 虚拟环境，安装与 GPU 驱动匹配的 PyTorch 和 `requirements.txt` 中的依赖。训练需要 CUDA，SlowFast 还需要 BF16 和 NCCL。仅做 CPU 推理时可用 `onnxruntime` 替换 `onnxruntime-gpu`，同一新环境只安装其中一种。

```bash
git clone https://github.com/XbotTech/tennis_ball_models.git
cd tennis_ball_models
export PATH=/mnt/data_7t/chenpeng/miniforge3/envs/swift/bin:$PATH
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python tcn/check.py
python slowfast/check.py
./court_keypoints/court check
./wasb/wasb check
```

如果只使用一个模型，只需运行对应检查。Court keypoints 的训练与导出还需外部 ultralytics 源码，默认位于 `/mnt/data_7t/chenpeng/project/tools/ultralytics-main`，可用 `ULTRALYTICS_ROOT` 覆盖。WASB 使用 Python 3.10 和独立的 `wasb/requirements.txt`，默认从 `wasb/.venv` 运行；其他模型可执行 `python -m pip install -r requirements.txt`。原服务器验证环境使用 PyTorch 2.11、NumPy 2.5、SciPy 1.18、ONNX 1.22 和 Pillow 13。

## 训练与历史实验的数据访问

TCN 和 SlowFast 沿用相同的 273 条训练视频和 54 条验证视频。训练集含 246 条 TSM 数据源视频及 27 条完整比赛，验证集对应 41 条和 13 条。TSM 在此只表示数据来源。SlowFast 动作组合评测使用 10 条实拍，TCN 使用扩充后的 12 条实拍。Court keypoints 使用独立的 772 张球场关键点标注，训练 678 张、验证 54 张，另有 40 张辅助观察图。WASB 使用审核后的 640×360 训练集、验证集、帧缓存和历史权重，新检出目录通过 `./wasb/wasb link` 从原工程建立只读输入链接。

下表是训练和历史检查脚本的默认挂载点。离线推理默认从上方正式模型路径加载。

| 环境变量 | 默认服务器目录 |
| --- | --- |
| `TCN_ROOT` | `/mnt/data_7t/chenpeng/project/tools/tennis_ball/action_recog_tcn` |
| `SLOWFAST_ROOT` | `/mnt/data_7t/chenpeng/project/tools/tennis_ball/action_recog` |
| `COURT_ROOT` | `/mnt/data_7t/chenpeng/project/tools/tennis_ball/court_keypoints` |
| `WASB_ROOT` | `/mnt/data_7t/xiaoshu/code/ball_detect` |

公开仓库不提供服务器访问权限。使用已有授权账号直接在服务器运行，或将对应目录以只读方式挂载到本地，保持目录层级及相对软链接，再将环境变量设为挂载点。代码只读取文档列出的数据与模型文件，不导入服务器旧仓库中的 Python 模块。若检查出现 PermissionError，请由数据管理员核对目录遍历和文件读取权限。不要把私有数据或凭据提交到 Git。

## 复现范围

- TCN 从冻结的 Joint3 和已审核的训练窗口出发，重新构造特征，训练网前、深度和时序修正模块，再融合两组已保存的评分树。正式 P0 还复用历史下网头，相关权重及训练缓存见 TCN 说明。
- SlowFast 从已训练的 crop64 基线出发，读取八帧窗口，全模型微调并按验证集选模。
- Court keypoints 从网页标注快照出发，准备固定矩形输入数据集，两阶段训练 YOLO26m-pose。Court18 复用冻结的 16 点模型特征，在已审核快照上训练网柱上沿分支并导出 ONNX。
- WASB 从审核后的训练/验证集和外部初始权重出发，训练或微调 HRNet 网球热力图检测器，并支持推理、评估、ONNX 与 RKNN 导出。
- 输入从模型所需的轨迹、RGB 窗口、球场图像或三帧图像开始。视频解码、检测器预训练和人工标注系统在本仓库范围之外。
- 默认推理使用服务器当前权重。训练写入指定的新目录，评估或推理新权重时请显式传入路径。实拍测试与训练数据保持分离。

参见 [第三方声明](NOTICE.md)。
