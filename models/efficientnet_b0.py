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
