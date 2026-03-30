import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class EfficientNetBackbone(nn.Module):
    """
    EfficientNet-B0 backbone adapted for single-channel radar images.

    Args:
        pretrained (bool): If True, load ImageNet pretrained weights (default: True)

    Architecture:
        - Modified first Conv2d: 1-channel input (averaged from 3-channel ImageNet)
        - All layers trainable (full fine-tuning)
        - Outputs 1280-d feature vector per image
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()

        # Load pretrained EfficientNet-B0
        if pretrained:
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1
            self.backbone = efficientnet_b0(weights=weights)
        else:
            self.backbone = efficientnet_b0(weights=None)

        # D-03: Adapt first conv for 1-channel radar input
        # Original: Conv2d(3, 32, kernel_size=3, stride=2, padding=1)
        # Get the original conv1 layer
        original_conv1 = self.backbone.features[0][0]  # Conv2d(3, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)

        # Create new 1-channel conv with averaged weights
        new_conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=original_conv1.kernel_size,
            stride=original_conv1.stride,
            padding=original_conv1.padding,
            bias=original_conv1.bias is not None
        )

        # Average the 3-channel ImageNet weights across channel dimension
        with torch.no_grad():
            # original_conv1.weight shape: (32, 3, 3, 3) -> mean to (32, 1, 3, 3)
            new_conv1.weight = nn.Parameter(original_conv1.weight.mean(dim=1, keepdim=True))

        # Replace the first conv layer
        self.backbone.features[0][0] = new_conv1

        # D-04: Full fine-tuning - ensure all layers are trainable
        for param in self.backbone.parameters():
            param.requires_grad = True

        # Remove the original classifier to get feature extractor only
        # EfficientNet-B0 features output 1280-d tensor after avgpool
        self.backbone.classifier = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from radar images.

        Args:
            x: torch.Tensor of shape (batch, 1, 224, 224)

        Returns:
            torch.Tensor of shape (batch, 1280) - feature vectors
        """
        # Forward through feature extractor
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)  # (batch, 1280)
        return x

    def get_feature_dim(self) -> int:
        """Return the dimension of extracted features."""
        return 1280


class RadarClassifier(nn.Module):
    """
    Complete radar image classifier: EfficientNet-B0 backbone + 3-class MLP head.

    Args:
        pretrained (bool): If True, load ImageNet pretrained backbone (default: True)
        num_classes (int): Number of output classes (default: 3)
        dropout_rate (float): Dropout probability in head (default: 0.3)

    Attributes:
        classes (list): Class names in order ['heavy_rain', 'hail', 'normal']
        class_to_idx (dict): Mapping from class name to index

    Input:
        x: torch.Tensor of shape (batch, 1, 224, 224) - single-channel radar images

    Output:
        torch.Tensor of shape (batch, 3) - raw logits for CrossEntropyLoss
    """

    classes = ["heavy_rain", "hail", "normal"]
    class_to_idx = {"heavy_rain": 0, "hail": 1, "normal": 2}

    def __init__(
        self,
        pretrained: bool = True,
        num_classes: int = 3,
        dropout_rate: float = 0.3,
    ):
        super().__init__()

        # Backbone: EfficientNet-B0 adapted for 1-channel radar input
        self.backbone = EfficientNetBackbone(pretrained=pretrained)

        # D-06: MLP classification head
        # Input: 1280-d features from backbone
        # Architecture: Linear(1280, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 3)
        feature_dim = self.backbone.get_feature_dim()  # 1280
        hidden_dim = 256

        self.head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),  # 1280 -> 256
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),           # p=0.3 per D-08
            nn.Linear(hidden_dim, num_classes),  # 256 -> 3
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Classify radar images into heavy_rain, hail, or normal.

        Args:
            x: torch.Tensor of shape (batch, 1, 224, 224)

        Returns:
            torch.Tensor of shape (batch, 3) - raw logits (not softmax)
        """
        # Extract features from backbone
        features = self.backbone(x)  # (batch, 1280)

        # Classify through MLP head
        logits = self.head(features)  # (batch, 3)

        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return softmax probabilities (for inference only, not for training).

        Args:
            x: torch.Tensor of shape (batch, 1, 224, 224)

        Returns:
            torch.Tensor of shape (batch, 3) - softmax probabilities
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return class indices (for inference only).

        Args:
            x: torch.Tensor of shape (batch, 1, 224, 224)

        Returns:
            torch.Tensor of shape (batch,) - class indices (0=heavy_rain, 1=hail, 2=normal)
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)
