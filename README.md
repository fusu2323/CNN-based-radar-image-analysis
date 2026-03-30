# CNN-Based Radar Image Analysis for Extreme Weather Detection

基于卷积神经网络(CNN)的雷达图像分析系统，用于识别强降水和冰雹等极端天气事件。

## 项目概述

本项目是课程作业，旨在利用深度学习技术对气象雷达图像进行分析，自动检测和分类极端降水天气。系统采用卷积神经网络(CNN)作为核心模型，实现对雷达回波图像的智能识别。

## 技术栈

- **深度学习框架**: PyTorch / TensorFlow
- **编程语言**: Python 3.8+
- **数据处理**: NumPy, Pandas, OpenCV
- **可视化**: Matplotlib, Seaborn

## 项目结构

```
CNN-based-radar-image-analysis/
├── data/                  # 数据集目录
│   ├── train/            # 训练数据
│   └── test/             # 测试数据
├── models/                # 模型定义
├── notebooks/            # Jupyter notebooks
├── scripts/              # 训练和测试脚本
├── README.md
└── requirements.txt
```

## 主要功能

- 雷达图像数据预处理与增强
- CNN模型构建与训练
- 极端天气(强降水/冰雹)分类识别
- 模型评估与可视化

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 数据准备

将雷达图像数据放入 `data/` 目录，目录结构如下：

```
data/
├── heavy_rain/          # 强降水样本
├── hail/                # 冰雹样本
└── normal/              # 正常天气样本
```

### 训练模型

```bash
python scripts/train.py --epochs 50 --batch_size 32
```

### 测试与评估

```bash
python scripts/evaluate.py --model best_model.pth
```

## 课程信息

- **课程**: 深度学习应用实践
- **选题**: 基于CNN的雷达图像极端天气识别

## 参考资料

- 气象雷达原理
- 卷积神经网络图像分类
- PyTorch/TensorFlow深度学习框架文档
