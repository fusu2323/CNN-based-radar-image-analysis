import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class EfficientNetBackbone(nn.Module):
    """
    EfficientNet-B0 backbone for RGB cloud image classification.

    Args:
        pretrained (bool): If True, load ImageNet pretrained weights (default: True)

    Architecture:
        - Standard 3-channel input (ImageNet pretrained)
        - All layers trainable (full fine-tuning)
        - Outputs 1280-d feature vector per image
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()

        # Load pretrained EfficientNet-B0 with standard 3-channel ImageNet weights
        if pretrained:
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1
            self.backbone = efficientnet_b0(weights=weights)
        else:
            self.backbone = efficientnet_b0(weights=None)

        # Full fine-tuning - ensure all layers are trainable
        for param in self.backbone.parameters():
            param.requires_grad = True

        # Remove the original classifier to get feature extractor only
        # EfficientNet-B0 features output 1280-d tensor after avgpool
        self.backbone.classifier = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from RGB images.

        Args:
            x: torch.Tensor of shape (batch, 3, 224, 224)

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
    Complete cloud image classifier: EfficientNet-B0 backbone + 4-class MLP head.

    Args:
        pretrained (bool): If True, load ImageNet pretrained backbone (default: True)
        num_classes (int): Number of output classes (default: 4)
        dropout_rate (float): Dropout probability in head (default: 0.3)

    Attributes:
        classes (list): Class names in order ['Cloudy', 'Rain', 'Shine', 'Sunrise']
        class_to_idx (dict): Mapping from class name to index

    Input:
        x: torch.Tensor of shape (batch, 3, 224, 224) - RGB cloud images

    Output:
        torch.Tensor of shape (batch, 4) - raw logits for CrossEntropyLoss
    """

    classes = ["Cloudy", "Rain", "Shine", "Sunrise"]
    class_to_idx = {"Cloudy": 0, "Rain": 1, "Shine": 2, "Sunrise": 3}

    def __init__(
        self,
        pretrained: bool = True,
        num_classes: int = 4,
        dropout_rate: float = 0.3,
    ):
        super().__init__()

        # Backbone: EfficientNet-B0 with standard 3-channel RGB input
        self.backbone = EfficientNetBackbone(pretrained=pretrained)

        # MLP classification head
        # Input: 1280-d features from backbone
        # Architecture: Linear(1280, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 4)
        feature_dim = self.backbone.get_feature_dim()  # 1280
        hidden_dim = 256

        self.head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),  # 1280 -> 256
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, num_classes),  # 256 -> 4
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Classify cloud images into Cloudy, Rain, Shine, or Sunrise.

        Args:
            x: torch.Tensor of shape (batch, 3, 224, 224)

        Returns:
            torch.Tensor of shape (batch, 4) - raw logits (not softmax)
        """
        # Extract features from backbone
        features = self.backbone(x)  # (batch, 1280)

        # Classify through MLP head
        logits = self.head(features)  # (batch, 4)

        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return softmax probabilities (for inference only, not for training).

        Args:
            x: torch.Tensor of shape (batch, 3, 224, 224)

        Returns:
            torch.Tensor of shape (batch, 4) - softmax probabilities
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return class indices (for inference only).

        Args:
            x: torch.Tensor of shape (batch, 3, 224, 224)

        Returns:
            torch.Tensor of shape (batch,) - class indices (0=Cloudy, 1=Rain, 2=Shine, 3=Sunrise)
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)
