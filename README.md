# Weather Cloud Classification with CNN

基于卷积神经网络(CNN)的云图天气分类系统，对云图进行天气类型识别（Cloudy / Rain / Shine / Sunrise）。

## 项目概述

本项目是**深度学习应用实践**课程作业，利用 CNN 对云图照片进行多分类识别。

**核心成果:** 训练好的 CNN 模型，测试集准确率 **97.42%**，Macro F1 **0.97**

## 技术栈

- **深度学习框架**: PyTorch 2.x
- **预训练模型**: EfficientNet-B0 (ImageNet 权重)
- **编程语言**: Python 3.10+
- **数据处理**: NumPy, Pandas, PIL, albumentations
- **可视化**: Matplotlib, Seaborn

## 项目结构

```
weather-cloud-classification/
├── data/                     # 云图数据集
│   ├── train/                # 训练集 (2074 张)
│   ├── val/                  # 验证集 (646 张)
│   └── test/                 # 测试集 (620 张)
│       ├── Cloudy/           # 多云
│       ├── Rain/             # 下雨
│       ├── Shine/            # 晴天
│       └── Sunrise/          # 日出
├── models/
│   ├── efficientnet_b0.py     # EfficientNetBackbone + RadarClassifier
│   └── best_cloud_classifier.pt  # 训练好的模型 (52MB)
├── scripts/
│   ├── train.py              # 训练脚本
│   ├── evaluate.py           # 评估脚本
│   └── plot_training_curves.py  # 训练曲线绘图
├── src/data/
│   ├── dataset.py            # CloudDataset 数据加载
│   └── transforms.py         # 数据增强 pipeline
└── results/
    ├── training_log.csv      # 训练日志
    ├── confusion_matrix.png   # 混淆矩阵热力图
    ├── sample_predictions.png # 预测样本网格
    └── training_curves.png   # 训练曲线
```

## 快速开始

### 安装依赖

```bash
pip install torch torchvision albumentations scikit-learn seaborn matplotlib pandas pillow
```

### 数据准备

一键下载并整理数据集（会自动划分 train/val/test）：

```bash
bash setup.sh
```

或手动下载 Kaggle [multiclass-weather-dataset](https://www.kaggle.com/datasets/pratik2901/multiclass-weather-dataset)，按 `data/{train,val,test}/{Cloudy,Rain,Shine,Sunrise}/` 结构放置。

### 训练模型（20个 epoch，GPU 推荐）

```bash
PYTHONPATH=. python scripts/train.py --data-dir data --epochs 20 --batch-size 32
```

### 评估模型

> `models/best_cloud_classifier.pt` 已包含在仓库中（52MB），可直接评估，无需重新训练。

```bash
PYTHONPATH=. python scripts/evaluate.py --checkpoint models/best_cloud_classifier.pt --data-dir data
```

### 生成训练曲线

```bash
PYTHONPATH=. python scripts/plot_training_curves.py
```

## 模型架构

- **骨干网络**: EfficientNet-B0（ImageNet 预训练权重，1280维特征输出）
- **分类头**: MLP（Linear 1280→256 → ReLU → Dropout 0.3 → Linear 256→4）
- **优化器**: AdamW（差异化学习率：骨干 1e-5，分类头 1e-3）
- **学习率调度**: ReduceLROnPlateau（监控 val_f1，factor=0.5，patience=3）
- **损失函数**: CrossEntropyLoss + sqrt 逆频率加权

## 训练结果（3 epochs 快速验证）

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Val F1 |
|-------|-----------|-----------|----------|---------|--------|
| 0 | 0.4529 | 85.4% | 0.1406 | 97.2% | 97.3% |
| 1 | 0.1300 | 95.6% | 0.0795 | 98.1% | 98.2% |
| 2 | 0.1159 | 96.0% | 0.0729 | 98.5% | 98.5% |

**测试集准确率: 97.42% | Macro F1: 0.97**

## 课程信息

- **课程**: 深度学习应用实践
- **选题**: 基于 CNN 的云图天气分类
