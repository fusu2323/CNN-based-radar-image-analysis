# 里程碑 v1.0 — 项目总结

**生成日期:** 2026-03-30
**用途:** 团队 onboarding 和项目审查

---

## 1. 项目概述

**项目名称:** Weather Cloud Classification with CNN
**课程:** 深度学习应用实践
**核心价值:** 一个训练好的 CNN 模型，能够对云图进行天气分类（Cloudy / Rain / Shine / Sunrise），达到较高准确率。

**目标用户:** 课程作业评审、深度学习初学者

**当前状态:** 所有 4 个阶段已完成，端到端 pipeline 已打通，实物模型已训练完毕。

---

## 2. 技术架构与关键决策

- **框架:** PyTorch（学术界最常用，调试友好）
- **骨干网络:** EfficientNet-B0（ImageNet 预训练权重）→ 特征提取器（1280维向量）
- **分类头:** MLP（Linear 1280→256 → ReLU → Dropout 0.3 → Linear 256→4）
- **优化器:** AdamW（差异化学习率：骨干 1e-5，分类头 1e-3）
- **学习率调度:** ReduceLROnPlateau（监控 val_f1，factor=0.5，patience=3）
- **损失函数:** CrossEntropyLoss + sqrt逆频率加权（缓解类别不平衡）
- **归一化:** ImageNet mean/std（[0.485, 0.456, 0.406] / [0.229, 0.224, 0.225]）
- **数据增强:** albumentations（Resize + 旋转90° + 水平翻转 + 垂直翻转 + 亮度抖动）

**数据版本（最终实际版）:**
- 数据集: Kaggle multiclass-weather-dataset
- 类别: Cloudy / Rain / Shine / Sunrise（**4类**，而非规划时的3类）
- 数据划分: train 2074张 / val 646张 / test 620张

---

## 3. 各阶段交付物

| 阶段 | 名称 | 状态 | 总结 |
|------|------|------|------|
| 01 | Data Pipeline Foundation | ✅ 完成 | RadarDataset类、目录结构、ImageNet归一化、数据增强 |
| 02 | Model Architecture | ✅ 完成 | EfficientNet-B0骨干 + 4类MLP分类头 |
| 03 | Training Infrastructure | ✅ 完成 | train.py（训练循环 + 检查点）、evaluate.py |
| 04 | Evaluation & Visualization | ✅ 完成 | 混淆矩阵热力图、预测样本网格、训练曲线 |

---

## 4. 需求覆盖

| 需求 | 描述 | 状态 |
|------|------|------|
| DATA-01 | 加载和预处理云图数据集 | ✅ 已满足 |
| DATA-02 | ImageNet 归一化 | ✅ 已满足 |
| DATA-03 | 训练/验证集划分 | ✅ 已满足 |
| AUG-01 | 数据增强 pipeline | ✅ 已满足 |
| MODEL-01 | CNN 架构设计 | ✅ 已满足 |
| MODEL-02 | 训练循环与检查点 | ✅ 已满足 |
| MODEL-03 | 评估指标（准确率、精确率、召回率、F1） | ✅ 已满足 |
| TRAIN-01 | 训练脚本 | ✅ 已满足 |
| EVAL-01 | 混淆矩阵 + 分类报告 | ✅ 已满足 |
| EVAL-02 | Macro F1 作为主指标 | ✅ 已满足 |
| EVAL-03 | 分类报告 | ✅ 已满足 |
| VIZ-01 | 训练曲线（loss + accuracy） | ✅ 已满足 |
| VIZ-02 | 混淆矩阵热力图 | ✅ 已满足 |
| VIZ-03 | 预测样本网格 | ✅ 已满足 |

---

## 5. 关键决策日志

| 决策 | 原因 | 阶段 |
|------|------|------|
| EfficientNet-B0 而非 ResNet-50 | 更好的 accuracy/compute 权衡 | Phase 02 |
| 差异化学习率（骨干 1e-5，分类头 1e-3） | 预训练特征需要小学习率微调 | Phase 03 |
| ReduceLROnPlateau 监控 val_f1 | macro F1 是主要业务指标 | Phase 03 |
| Sqrt 逆频率加权 CrossEntropyLoss | 缓解类别不平衡（Rain类样本最少） | Phase 03 |
| Kaggle cloud dataset 而非雷达数据 | 雷达数据集未成功获取，改为云图数据集 | 项目中期 |
| 4类（Cloudy/Rain/Shine/Sunrise）而非原计划的3类 | Kaggle数据集就是这样 | 数据重组时 |

---

## 6. 技术债务与遗留项

**已解决的技术债:**
- 原代码是为雷达图设计的（单通道 + dBZ归一化），已修改为 RGB + ImageNet 归一化
- 模型骨干第一层从1通道改回标准3通道
- 分类头从3类改为4类（匹配实际数据集）

**当前 pipeline 的已知限制:**
- 仅用 3 个 epoch 训练（快速验证用），正式训练建议 20 个 epoch
- CPU 训练，速度较慢；GPU 训练预计快 10-20 倍

---

## 7. 快速上手

### 运行完整 pipeline

```bash
# 1. 训练模型（20个epoch，GPU推荐）
PYTHONPATH=. python scripts/train.py --data-dir data --epochs 20 --batch-size 32

# 2. 评估模型
PYTHONPATH=. python scripts/evaluate.py --checkpoint models/best_cloud_classifier.pt --data-dir data

# 3. 生成训练曲线
PYTHONPATH=. python scripts/plot_training_curves.py
```

### 项目结构

```
├── data/                  # 云图数据集（Cloudy/Rain/Shine/Sunrise）
│   ├── train/            # 2074 张训练图
│   ├── val/              # 646 张验证图
│   └── test/             # 620 张测试图
├── models/                # 模型定义
│   ├── efficientnet_b0.py  # EfficientNetBackbone + RadarClassifier
│   └── best_cloud_classifier.pt  # 训练好的模型
├── scripts/               # 训练和评估脚本
│   ├── train.py            # 训练循环
│   ├── evaluate.py         # 评估 + 可视化
│   └── plot_training_curves.py  # 训练曲线绘图
├── src/data/              # 数据处理
│   ├── dataset.py          # CloudDataset 类
│   └── transforms.py       # albumentations 增强 pipeline
└── results/               # 输出产物
    ├── training_log.csv     # 训练日志
    ├── confusion_matrix.png  # 混淆矩阵热力图
    ├── sample_predictions.png  # 预测样本网格
    └── training_curves.png   # 训练曲线
```

### 依赖安装

```bash
pip install torch torchvision albumentations scikit-learn seaborn matplotlib pandas pillow
```

---

## 8. 训练结果

**验证集（3 epochs）:**

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Val F1 |
|-------|-----------|-----------|----------|---------|--------|
| 0 | 0.4529 | 85.4% | 0.1406 | 97.2% | 97.3% |
| 1 | 0.1300 | 95.6% | 0.0795 | 98.1% | 98.2% |
| 2 | 0.1159 | 96.0% | 0.0729 | 98.5% | 98.5% |

**测试集准确率: 97.42% | Macro F1: 0.97**

---

## 9. 统计

- **时间线:** 2026-03-30（单日完成）
- **阶段数:** 4 / 4 完成
- **提交数:** 22 次 commits
- **主要文件变更:** train.py, evaluate.py, dataset.py, efficientnet_b0.py, transforms.py
- **产物:** models/best_cloud_classifier.pt (52MB), 4个可视化PNG文件

---

*本总结涵盖 v1.0 里程碑的全部交付物。如有问题，请查看各阶段的 SUMMARY.md 和 VERIFICATION.md 文件。*
