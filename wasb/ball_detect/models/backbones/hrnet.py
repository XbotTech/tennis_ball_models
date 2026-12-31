"""HRNet backbone（忠实复刻 WASB 用的 HRNet，保证权重键名一致）。

模块名与官方 WASB-SBDT 的 ``hrnet.py`` 完全一致（``conv1``/``bn1``/``conv2``/
``bn2``/``layer1``/``transition1..3``/``stage2..4``/``final_layers``），因此可
直接 ``load_state_dict`` 加载 ``wasb_tennis_best.pth.tar`` 的权重。

结构（WASB tennis 配置）：stem(9→64) → stage1(Bottleneck, 32→128) →
stage2/3/4（HRNet 多分支 2/3/4 分支，16~128 通道）→ final 1x1 conv → 热图。
"""

from __future__ import annotations

import torch
import torch.nn as nn

BN_MOMENTUM = 0.1


def conv3x3(in_planes: int, out_planes: int, stride: int = 1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out


class HighResolutionModule(nn.Module):
    def __init__(self, num_branches, blocks, num_blocks, num_inchannels,
                 num_channels, fuse_method, multi_scale_output=True):
        super().__init__()
        self.num_inchannels = num_inchannels
        self.fuse_method = fuse_method
        self.num_branches = num_branches
        self.multi_scale_output = multi_scale_output
        self.branches = self._make_branches(num_branches, blocks, num_blocks, num_channels)
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(True)

    def _make_one_branch(self, branch_index, block, num_blocks, num_channels, stride=1):
        downsample = None
        if stride != 1 or self.num_inchannels[branch_index] != num_channels[branch_index] * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.num_inchannels[branch_index],
                          num_channels[branch_index] * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(num_channels[branch_index] * block.expansion, momentum=BN_MOMENTUM),
            )
        layers = [block(self.num_inchannels[branch_index], num_channels[branch_index], stride, downsample)]
        self.num_inchannels[branch_index] = num_channels[branch_index] * block.expansion
        for _ in range(1, num_blocks[branch_index]):
            layers.append(block(self.num_inchannels[branch_index], num_channels[branch_index]))
        return nn.Sequential(*layers)

    def _make_branches(self, num_branches, block, num_blocks, num_channels):
        return nn.ModuleList([self._make_one_branch(i, block, num_blocks, num_channels) for i in range(num_branches)])

    def _make_fuse_layers(self):
        if self.num_branches == 1:
            return None
        num_branches = self.num_branches
        num_inchannels = self.num_inchannels
        fuse_layers = []
        for i in range(num_branches if self.multi_scale_output else 1):
            fuse_layer = []
            for j in range(num_branches):
                if j > i:
                    fuse_layer.append(nn.Sequential(
                        nn.Conv2d(num_inchannels[j], num_inchannels[i], 1, 1, 0, bias=False),
                        nn.BatchNorm2d(num_inchannels[i]),
                        nn.Upsample(scale_factor=2 ** (j - i), mode='nearest')))
                elif j == i:
                    fuse_layer.append(None)
                else:
                    conv3x3s = []
                    for k in range(i - j):
                        if k == i - j - 1:
                            out_ch = num_inchannels[i]
                            conv3x3s.append(nn.Sequential(
                                nn.Conv2d(num_inchannels[j], out_ch, 3, 2, 1, bias=False),
                                nn.BatchNorm2d(out_ch)))
                        else:
                            out_ch = num_inchannels[j]
                            conv3x3s.append(nn.Sequential(
                                nn.Conv2d(num_inchannels[j], out_ch, 3, 2, 1, bias=False),
                                nn.BatchNorm2d(out_ch),
                                nn.ReLU(True)))
                    fuse_layer.append(nn.Sequential(*conv3x3s))
            fuse_layers.append(nn.ModuleList(fuse_layer))
        return nn.ModuleList(fuse_layers)

    def get_num_inchannels(self):
        return self.num_inchannels

    def forward(self, x):
        if self.num_branches == 1:
            return [self.branches[0](x[0])]
        for i in range(self.num_branches):
            x[i] = self.branches[i](x[i])
        x_fuse = []
        for i in range(len(self.fuse_layers)):
            y = x[0] if i == 0 else self.fuse_layers[i][0](x[0])
            for j in range(1, self.num_branches):
                if i == j:
                    y = y + x[j]
                else:
                    y = y + self.fuse_layers[i][j](x[j])
            x_fuse.append(self.relu(y))
        return x_fuse


blocks_dict = {'BASIC': BasicBlock, 'BOTTLENECK': Bottleneck}


class TemporalDifferenceStem(nn.Module):
    """Fuse the four ordered, signed differences of five shared frame features."""

    def __init__(self, channels, stride):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(8, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True))
        self.mix = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, channels, 1, bias=False))
        # Adding this path initially preserves all five baseline heatmaps.
        nn.init.zeros_(self.mix[-1].weight)

    def forward(self, rgb):
        b, _, h, w = rgb.shape
        features = self.encode(rgb.reshape(b * 5, 3, h, w))
        features = features.reshape(b, 5, 8, features.shape[-2], features.shape[-1])
        deltas = features[:, 1:] - features[:, :-1]
        return self.mix(deltas.flatten(1, 2))


class HRNet(nn.Module):
    """HRNet，配置与 WASB tennis 一致，模块名与官方 hrnet.py 一致。"""

    def __init__(self, frames_in: int = 3, frames_out: int = 3, out_scales=(0,),
                 stem_inplanes: int = 64, stem_strides=(1, 1),
                 stage1_block: str = 'BOTTLENECK', stage1_blocks=(1,), stage1_channels=(32,),
                 stage2_block: str = 'BASIC', stage2_blocks=(2, 2), stage2_channels=(16, 32),
                 stage3_block: str = 'BASIC', stage3_blocks=(2, 2, 2), stage3_channels=(16, 32, 64),
                 stage4_block: str = 'BASIC', stage4_blocks=(2, 2, 2, 2), stage4_channels=(16, 32, 64, 128),
                 num_deconvs: int = 0, final_conv_kernel: int = 1,
                 residual_input: bool = False,
                 norm_mean=(0.485, 0.456, 0.406),
                 norm_std=(0.229, 0.224, 0.225),
                 extra_in_channels: int = 0, split_residual: bool = False,
                 feature_branch: str = "", auxiliary_heatmap: bool = False, motion_attention: str = ""):
        super().__init__()
        self._frames_in = frames_in
        self._frames_out = frames_out
        self._residual_input = bool(residual_input)
        self._split_residual = bool(split_residual)
        if self._split_residual and (not self._residual_input or frames_in != 3):
            raise ValueError("split_residual requires residual_input and three frames")
        # 外部显式拼进来的额外输入通道数（例如单帧递推模型的
        # [残差 1ch, 上一帧热图 1ch]）。这些通道由调用方负责构造。
        self._extra_in_channels = int(extra_in_channels)
        self._out_scales = out_scales
        self._stem_strides = stem_strides
        self._stem_inplanes = stem_inplanes
        # 反归一化常量：输入 x = (f - mean) / std，残差必须回到 [0,1] 的真实帧上算，
        # 才是 cv2.absdiff + BGR2GRAY 的语义。persistent=False 不进 state_dict，
        # 旧 checkpoint 完全兼容。
        self.register_buffer("_res_mean", torch.tensor(norm_mean, dtype=torch.float32).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("_res_std", torch.tensor(norm_std, dtype=torch.float32).view(1, 3, 1, 1),
                             persistent=False)

        # Store adjacent differences in temporal order, or take the legacy mean.
        residual_channels = 2 if self._split_residual else int(self._residual_input)
        if feature_branch not in ("", "fusion", "shallow", "temporal", "temporal_multi"):
            raise ValueError(f"Unknown feature branch {feature_branch}")
        if feature_branch == "fusion":
            if not residual_input or split_residual or extra_in_channels:
                raise ValueError("fusion expects RGB and a single motion channel")
            residual_channels = 0  # motion has its own stem
        in_ch = 3 * frames_in + residual_channels + self._extra_in_channels
        self.conv1 = nn.Conv2d(in_ch, stem_inplanes, kernel_size=3, stride=stem_strides[0], padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(stem_inplanes, momentum=BN_MOMENTUM)
        if self._residual_input:
            # Newly added channels start at zero.
            with torch.no_grad():
                self.conv1.weight[:, 3 * frames_in:].zero_()
        self.conv2 = nn.Conv2d(stem_inplanes, stem_inplanes, kernel_size=3, stride=stem_strides[1], padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(stem_inplanes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)

        block = blocks_dict[stage1_block]
        self.layer1 = self._make_layer(block, stem_inplanes, stage1_channels[0], stage1_blocks[0])
        stage1_out = block.expansion * stage1_channels[0]

        self.transition1 = self._make_transition_layer(
            [stage1_out], [c * blocks_dict[stage2_block].expansion for c in stage2_channels])
        self.stage2, pre_channels = self._make_stage(
            stage2_block, stage2_blocks, stage2_channels, [c * blocks_dict[stage2_block].expansion for c in stage2_channels])

        self.transition2 = self._make_transition_layer(
            pre_channels, [c * blocks_dict[stage3_block].expansion for c in stage3_channels])
        self.stage3, pre_channels = self._make_stage(
            stage3_block, stage3_blocks, stage3_channels, [c * blocks_dict[stage3_block].expansion for c in stage3_channels])

        self.transition3 = self._make_transition_layer(
            pre_channels, [c * blocks_dict[stage4_block].expansion for c in stage4_channels])
        self.stage4, pre_channels = self._make_stage(
            stage4_block, stage4_blocks, stage4_channels, [c * blocks_dict[stage4_block].expansion for c in stage4_channels],
            multi_scale_output=True)
        # 各分支输出通道数，供时序头等外部模块按分辨率选择注入点
        self.branch_channels = [int(c) for c in pre_channels]

        self._num_branches = [len(stage2_blocks), len(stage3_blocks), len(stage4_blocks)]
        self.num_deconvs = num_deconvs
        self.deconv_layers = self._make_deconv_layers(num_deconvs, pre_channels[0])
        self.final_layers = self._make_final_layers(frames_out, out_scales, pre_channels, final_conv_kernel)

        # Construct after the standard model to preserve its RNG initialization.
        self.motion_stem = self.shallow_skip = self.aux_head = None
        self.temporal_stem = None
        self.temporal_down = None
        if feature_branch in ("temporal", "temporal_multi"):
            if (frames_in, frames_out) != (5, 5) or not residual_input or extra_in_channels:
                raise ValueError("temporal expects five RGB frames, residual input and five maps")
            self.temporal_stem = TemporalDifferenceStem(stem_inplanes, stem_strides[0])
            if feature_branch == "temporal_multi":
                # Reuse the aligned temporal residual. Preserve U at initialization.
                self.temporal_down = nn.ModuleList([
                    nn.Conv2d(stem_inplanes, self.branch_channels[i], 3, stride=2**i,
                              padding=1, bias=False) for i in (1, 2)])
                for layer in self.temporal_down:
                    nn.init.zeros_(layer.weight)
        if feature_branch == "fusion":
            self.motion_stem = nn.Sequential(
                nn.Conv2d(1, 8, 3, stride=stem_strides[0], padding=1, bias=False),
                nn.BatchNorm2d(8), nn.ReLU(inplace=True),
                nn.Conv2d(8, stem_inplanes, 1, bias=False))
            nn.init.zeros_(self.motion_stem[-1].weight)
        if feature_branch == "shallow":
            if stem_strides[1] != 1:
                raise ValueError("Shallow skip requires equal stem and output resolutions")
            self.shallow_skip = nn.Conv2d(stem_inplanes, pre_channels[0], 1, bias=False)
            nn.init.zeros_(self.shallow_skip.weight)
        if auxiliary_heatmap:
            self.aux_head = nn.Conv2d(pre_channels[1], frames_out, 1)
            nn.init.constant_(self.aux_head.bias, -3.0)

        self.motion_attention = None
        if motion_attention:
            from ball_detect.models.motion_attention import MotionAttention
            if motion_attention not in ('low','raw') or feature_branch!='temporal' or not residual_input:
                raise ValueError("Motion attention requires the five-frame U backbone")
            self.motion_attention = MotionAttention(motion_attention=='raw')

    def _make_layer(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM))
        layers = [block(inplanes, planes, stride, downsample)]
        inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(inplanes, planes))
        return nn.Sequential(*layers)

    def _make_transition_layer(self, num_channels_pre, num_channels_cur):
        num_branches_cur = len(num_channels_cur)
        num_branches_pre = len(num_channels_pre)
        transition_layers = []
        for i in range(num_branches_cur):
            if i < num_branches_pre:
                if num_channels_cur[i] != num_channels_pre[i]:
                    transition_layers.append(nn.Sequential(
                        nn.Conv2d(num_channels_pre[i], num_channels_cur[i], 3, 1, 1, bias=False),
                        nn.BatchNorm2d(num_channels_cur[i], momentum=BN_MOMENTUM),
                        nn.ReLU(inplace=True)))
                else:
                    transition_layers.append(None)
            else:
                conv3x3s = []
                for j in range(i + 1 - num_branches_pre):
                    inchannels = num_channels_pre[-1]
                    outchannels = num_channels_cur[i] if j == i - num_branches_pre else inchannels
                    conv3x3s.append(nn.Sequential(
                        nn.Conv2d(inchannels, outchannels, 3, 2, 1, bias=False),
                        nn.BatchNorm2d(outchannels, momentum=BN_MOMENTUM),
                        nn.ReLU(inplace=True)))
                transition_layers.append(nn.Sequential(*conv3x3s))
        return nn.ModuleList(transition_layers)

    def _make_stage(self, block_name, num_blocks, num_channels, num_inchannels, multi_scale_output=True):
        block = blocks_dict[block_name]
        modules = []
        for i in range(1):
            modules.append(HighResolutionModule(
                len(num_blocks), block, num_blocks, num_inchannels, num_channels,
                'SUM', multi_scale_output))
            num_inchannels = modules[-1].get_num_inchannels()
        return nn.Sequential(*modules), num_inchannels

    def _make_deconv_layers(self, num_deconvs, input_channels):
        return nn.ModuleList([])  # WASB 配置 num_deconvs=0

    def _make_final_layers(self, frames_out, out_scales, channels, kernel_size):
        return nn.ModuleList([
            nn.Conv2d(in_channels=channels[scale], out_channels=frames_out, kernel_size=kernel_size)
            for scale in out_scales
        ])

    def _prepare_input(self, x, return_diffs=False):
        """可选的内部残差通道（仅 frames_in>1 的窗口模型使用）。"""
        if self._residual_input:
            frames = x.chunk(self._frames_in, dim=1)

            # 输入已经被数据集归一化成 (f - mean) / std；先反解回 [0,1] 再算残差，
            # 否则残差幅值会被 1/std 放大约 4.4 倍、不是 0-1 值域。
            frames = [torch.clamp(f * self._res_std + self._res_mean, 0.0, 1.0)
                      for f in frames]

            # 对齐 cv2.absdiff(frame, prev) + cv2.cvtColor(..., BGR2GRAY)：
            # 先逐通道取 abs，再用 RGB/BGR 亮度权重合成单通道。
            # 输入是 RGB（input_mode=rgb），权重按 R/G/B 排列。
            def _absdiff_gray(a, b):
                d = torch.abs(a - b)                       # [B,3,H,W]
                return (0.299 * d[:, 0:1] + 0.587 * d[:, 1:2]
                        + 0.114 * d[:, 2:3])               # [B,1,H,W]

            diffs = [_absdiff_gray(frames[i + 1], frames[i])
                     for i in range(len(frames) - 1)]
            res_map = (torch.cat(diffs, dim=1) if self._split_residual
                       else torch.stack(diffs, dim=0).mean(dim=0))
            x = torch.cat([x, res_map], dim=1)                # [B,10,H,W]
        if return_diffs:
            return x, torch.cat(diffs,dim=1)
        return x

    def extract_features(self, x, with_motion=False):
        """只跑到 stage4，返回多分辨率特征 ``y_list``（scale 0 分辨率最高）。

        把「特征提取」和「输出头」拆开，方便递推模型在 head 之前注入时序模块；
        ``forward`` / ``forward_with_features`` 的数值行为完全不变。
        """
        gate = None
        if self.motion_attention is not None:
            raw = self.motion_attention.high_resolution
            if x.shape[1] != (19 if raw else 15):
                raise ValueError("Motion attention input does not match the checkpoint")
            rgb = x[:,:15]
            delta = self.temporal_stem(rgb)
            if raw:
                pairs = x[:,15:]
                x = self._prepare_input(rgb)
            else:
                x,pairs = self._prepare_input(rgb,return_diffs=True)
            gate,motion = self.motion_attention(pairs)
        else:
            delta = self.temporal_stem(x) if self.temporal_stem is not None else None
            x = self._prepare_input(x)
        if self.motion_stem is not None:
            x = self.conv1(x[:, :-1]) + self.motion_stem(x[:, -1:])
        else:
            x = self.conv1(x)
        if delta is not None:
            x = x + delta
        x = self.bn1(x)
        x = self.relu(x)
        if gate is not None:
            x = x * gate
        skip = self.shallow_skip(x) if self.shallow_skip is not None else None
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.layer1(x)

        # transition1: 1 → 2 分支（都从 layer1 输出派生）
        x_list = [self.transition1[i](x) if self.transition1[i] is not None else x
                  for i in range(self._num_branches[0])]
        y_list = self.stage2(x_list)
        if self.temporal_down is not None:
            y_list[1] = y_list[1] + self.temporal_down[0](delta)

        # transition2: 2 → 3 分支
        x_list = []
        for i in range(self._num_branches[1]):
            if self.transition2[i] is not None:
                x_list.append(self.transition2[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        y_list = self.stage3(x_list)
        if self.temporal_down is not None:
            y_list[2] = y_list[2] + self.temporal_down[1](delta)

        # transition3: 3 → 4 分支
        x_list = []
        for i in range(self._num_branches[2]):
            if self.transition3[i] is not None:
                x_list.append(self.transition3[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        y_list = self.stage4(x_list)
        if skip is not None:
            y_list[0] = y_list[0] + skip
        if with_motion:
            return y_list,motion
        return y_list

    def forward_head(self, y_list):
        """``y_list`` -> {scale: logits}；默认只输出 scale 0。"""
        y_out = {}
        for scale in self._out_scales:
            x = y_list[scale]
            for i in range(self.num_deconvs):
                x = self.deconv_layers[i][scale](x)
            y_out[scale] = self.final_layers[scale](x)
        return y_out

    def _forward_backbone(self, x):
        """返回 (y_out: dict[int, Tensor], y_list: list[Tensor])。"""
        y_list = self.extract_features(x)
        return self.forward_head(y_list), y_list

    def forward(self, x, with_motion=False):
        if with_motion:
            if self.motion_attention is None:
                raise ValueError("No motion branch")
            y_list, motion = self.extract_features(x,with_motion=True)
            return self.forward_head(y_list),motion
        y_out, _ = self._forward_backbone(x)
        return y_out

    def forward_with_features(self, x):
        """返回 (heatmap_dict, y_list)；y_list[0] 为最高分辨率分支。"""
        return self._forward_backbone(x)
