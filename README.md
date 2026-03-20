# GAFTrack：基于门控自适应融合的 RGB-T 视觉跟踪

基于共享 ViT-B/16 主干网络的双模态 RGB-T（可见光 + 热红外）视觉跟踪器，核心创新为**门控自适应融合模块（GAFM）**，实现自适应多模态融合。

## 方法概述

RGB-T 跟踪的挑战在于：两种模态在不同场景、不同时刻的信息质量差异显著（如热目标在可见光下模糊，或强光干扰导致 RGB 退化），固定权重融合策略无法适应这种动态变化。

GAFTrack 基于 [OSTrack](https://github.com/botaoye/OSTrack)（ECCV 2022）扩展至双模态设定，通过 GAFM 在每个样本、每帧中**自适应地估计两路模态的重要性权重**，主要包含：

- **门控 MLP**：从全局场景描述子估计当前帧 RGB/TIR 的贡献权重
- **适配器残差**：轻量 LoRA 风格瓶颈 MLP，在融合前对每路特征进行自适应投影，无需修改预训练主干权重
- **三种辅助损失**：训练期间引导门控 MLP 学习有意义的模态权重

## 网络结构

```
RGB 模板  ──┐                        ┌── RGB 搜索 tokens (B, 256, 768)
            ├── 共享 ViT-B/16 主干 ──┤                                   ──→ GAFM ──→ CENTER 检测头 ──→ 预测框
TIR 模板  ──┘                        └── TIR 搜索 tokens (B, 256, 768)
```

**主干输出 token 布局**：`(B, 640, 768)`

```
[0:64]    RGB 模板 tokens    [64:320]  RGB 搜索 tokens
[320:384] TIR 模板 tokens    [384:640] TIR 搜索 tokens
```

**GAFM** 将两路各 256 个搜索 token 融合为单一特征图 `(B, 256, 768)`，再重塑为 `(B, 768, 16, 16)` 送入 CENTER 检测头预测目标框。

## 环境依赖

```
Python >= 3.8
PyTorch >= 1.13
timm == 0.5.4
fvcore
easydict
PyYAML
scipy
opencv-python
```

安装依赖：

```bash
pip install -r requirements.txt
```

## 数据准备

下载 [LasHeR](https://github.com/BUGPLEASEOUT/LasHeR) 数据集，按如下结构组织：

```
data/
└── lasher/
    ├── trainingset/
    └── testingset/
```

然后修改 `lib/train/admin/local.py` 和 `lib/test/evaluation/local.py` 中的数据集路径为本地实际路径。

## 预训练权重

下载 OSTrack 预训练主干：

| 文件名 | 说明 |
|--------|------|
| `OSTrack_ep0300.pth.tar` | OSTrack ViT-B/16，在 LaSOT + GOT-10k + TrackingNet + COCO 上预训练 |

将文件放置于 `pretrained_models/` 目录下。

## 训练

```bash
# 完整 GAFM（门控 + 适配器）
python tracking/train.py --script gaftrack --config ablation_1_full_gafm --save_dir output --mode multiple --nproc_per_node 4

# 仅门控消融
python tracking/train.py --script gaftrack --config ablation_2_gate_only --save_dir output --mode multiple --nproc_per_node 4

# 仅适配器消融
python tracking/train.py --script gaftrack --config ablation_3_adapter_only --save_dir output --mode multiple --nproc_per_node 4

# 简单平均基线
python tracking/train.py --script gaftrack --config ablation_4_simple_average --save_dir output --mode multiple --nproc_per_node 4
```

**默认训练配置**（详见 `experiments/gaftrack/ablation_1_full_gafm.yaml`）：

| 超参数 | 值 |
|--------|-----|
| 主干网络 | ViT-B/16（OSTrack 预训练初始化） |
| 主干学习率倍率 | 0.1 |
| 初始学习率 | 7.5e-5 |
| 批大小 | 24 |
| 训练轮数 | 15 |
| 优化器 | AdamW |
| 门控对比损失权重 | 0.5 |
| 门控熵损失权重 | 0.05 |
| 门控均衡损失权重 | 0.5 |

## 测试

```bash
python tracking/test.py --tracker_name gaftrack --tracker_param ablation_1_full_gafm
```

## 消融实验

通过四组配置系统验证 GAFM 各组件的贡献：

| 配置名 | 门控 MLP | 适配器残差 | 说明 |
|--------|----------|------------|------|
| `ablation_1_full_gafm` | ✓ | ✓ | 完整 GAFM（本文方法） |
| `ablation_2_gate_only` | ✓ | ✗ | 仅门控 MLP |
| `ablation_3_adapter_only` | ✗ | ✓ | 仅适配器残差 |
| `ablation_4_simple_average` | ✗ | ✗ | 简单 0.5/0.5 均值融合（基线） |

## 门控辅助损失

三种辅助损失共同引导门控 MLP 学习有意义的模态权重：

| 损失 | 权重 | 作用 |
|------|------|------|
| **门控熵损失** | 0.05 | 最大化门控权重的信息熵，鼓励平衡决策，避免模态退化 |
| **门控均衡损失** | 0.5 | 惩罚极端权重（>0.7），防止单模态过度主导 |
| **门控对比损失** | 0.5 | 对一路模态注入噪声后，要求门控对损坏模态降权 |

## 核心代码结构

```
lib/
├── models/
│   ├── layers/
│   │   └── gated_adapter_fusion.py   ← GAFM 核心实现（本文创新）
│   └── gaftrack/
│       ├── gaftrack.py               ← 主模型 GAFTrack，build_gaftrack()
│       └── vit_gaftrack.py           ← 双流 ViT-B/16 主干网络
├── config/gaftrack/config.py         ← 默认配置及 GAFM 超参数
├── train/actors/gaftrack.py          ← 训练 Actor，含门控辅助损失计算
└── test/tracker/gaftrack.py          ← 推理跟踪器
experiments/gaftrack/                 ← 4 组消融实验配置文件
```

## 引用

如果本工作对您有帮助，请引用基线跟踪器 OSTrack：

```bibtex
@inproceedings{ye2022ostrack,
  title={Joint Feature Learning and Relation Modeling for Tracking: A One-Stream Framework},
  author={Ye, Binbin and Chang, Hong and Ma, Bingpeng and Shan, Shiguang and Chen, Xilin},
  booktitle={ECCV},
  year={2022}
}
```

## 致谢

本项目基于 [OSTrack](https://github.com/botaoye/OSTrack) 开发，ViT 实现来自 [timm](https://github.com/rwightman/pytorch-image-models)，RGB-T 数据集使用 [LasHeR](https://github.com/BUGPLEASEOUT/LasHeR)。
