<!-- GSD:project-start source:PROJECT.md -->
## Project

**Weather Cloud Classification with CNN**

A course project implementing a CNN-based deep learning system to classify weather cloud types from satellite/aerial images. The system processes cloud imagery using convolutional neural networks for weather pattern recognition.

**Core Value:** The ONE thing this project must deliver: A trained CNN model that can classify cloud images into rainy, cloudy, or sunny weather categories with reasonable accuracy.
<!-- GSD:project-end -->

<!-- GSD:stack-start source:research/STACK.md -->
## Technology Stack

## Recommended Stack
### Core Technologies
| Technology | Version | Purpose | Why Recommended |
|------------|---------|---------|-----------------|
| **PyTorch** | 2.11.0 (stable) | Deep learning framework | Most common in academic settings, excellent debugging tools, dynamic computation graph. CUDA 12.6/12.8/13.0 support for GPU training. |
| **torchvision** | 0.26.0 | Pretrained models & transforms | Provides standard CNN architectures (ResNet, EfficientNet, VGG) with ImageNet pretrained weights. Essential transforms for data augmentation. |
| **Python** | 3.10+ | Language | Required by PyTorch 2.x and all supporting libraries. Python 3.10+ recommended for best performance and library support. |
### Supporting Libraries
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| **NumPy** | 2.4.0 | Numerical operations | Always - fundamental for array operations |
| **Pillow** | 12.1.1 | Image loading | Always - load cloud images for processing |
| **OpenCV** (opencv-python) | 4.13.0.92 | Image processing | When you need advanced image transformations, geometric operations |
| **albumentations** | latest | Data augmentation | Recommended over torchvision transforms - faster, more augmentation options |
| **matplotlib** | 3.10.8 | Visualization | Always - training curves, confusion matrices, cloud image display |
| **seaborn** | 0.13.2 | Statistical visualization | When creating publication-quality plots, heatmaps |
| **pandas** | 3.0.1 | Data handling | When organizing dataset metadata, logging results |
| **scikit-learn** | 1.8.0 | ML utilities | Train/test splitting, metrics (precision, recall, F1), confusion matrix |
### Development Tools
| Tool | Purpose | Notes |
|------|---------|-------|
| **Jupyter Notebook / JupyterLab** | Interactive development | Standard for ML experimentation; JupyterLab recommended for better UI |
| **Visual Studio Code** | IDE | Excellent Python support, Jupyter integration, debugging |
| **tensorboard** | Training visualization | Works with PyTorch via `torch.utils.tensorboard`; track loss/accuracy curves |
## Installation
## CNN Architecture Selection
| Architecture | Pretrained | When to Use |
|-------------|------------|-------------|
| **EfficientNet-B0** | Yes | Better accuracy/compute tradeoff; recommended for smaller datasets |
| **ResNet-50** | Yes | Good baseline; widely used, well-understood |
| **MobileNetV2** | Yes | If inference speed matters; less accurate |
| **ConvNeXt-Tiny** | Yes | Modern architecture; often better than ResNet |
## Sources
- PyTorch 2.11.0 documentation — https://pytorch.org/ [HIGH confidence - official source]
- torchvision 0.26.0 (PyPI) — https://pypi.org/project/torchvision/ [HIGH confidence - official package index]
- NumPy 2.4.0 (PyPI) — https://pypi.org/project/numpy/ [HIGH confidence - official package index]
- OpenCV 4.13.0.92 (PyPI) — https://pypi.org/project/opencv-python/ [HIGH confidence - official package index]
- albumentations documentation — https://albumentations.ai/docs/ [MEDIUM confidence - official docs]
- scikit-learn 1.8.0 (PyPI) — https://pypi.org/project/scikit-learn/ [HIGH confidence - official package index]
- matplotlib 3.10.8 (PyPI) — https://pypi.org/project/matplotlib/ [HIGH confidence - official package index]
- seaborn 0.13.2 (PyPI) — https://pypi.org/project/seaborn/ [HIGH confidence - official package index]
- pandas 3.0.1 (PyPI) — https://pypi.org/project/pandas/ [HIGH confidence - official package index]
- Pillow 12.1.1 (PyPI) — https://pypi.org/project/Pillow/ [HIGH confidence - official package index]
- Transfer learning tutorial (PyTorch) — https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html [HIGH confidence - official tutorial]
<!-- GSD:stack-end -->

<!-- GSD:conventions-start source:CONVENTIONS.md -->
## Conventions

Conventions not yet established. Will populate as patterns emerge during development.
<!-- GSD:conventions-end -->

<!-- GSD:architecture-start source:ARCHITECTURE.md -->
## Architecture

Architecture not yet mapped. Follow existing patterns found in the codebase.
<!-- GSD:architecture-end -->

<!-- GSD:workflow-start source:GSD defaults -->
## GSD Workflow Enforcement

Before using Edit, Write, or other file-changing tools, start work through a GSD command so planning artifacts and execution context stay in sync.

Use these entry points:
- `/gsd:quick` for small fixes, doc updates, and ad-hoc tasks
- `/gsd:debug` for investigation and bug fixing
- `/gsd:execute-phase` for planned phase work

Do not make direct repo edits outside a GSD workflow unless the user explicitly asks to bypass it.
<!-- GSD:workflow-end -->



<!-- GSD:profile-start -->
## Developer Profile

> Profile not yet configured. Run `/gsd:profile-user` to generate your developer profile.
> This section is managed by `generate-claude-profile` -- do not edit manually.
<!-- GSD:profile-end -->
