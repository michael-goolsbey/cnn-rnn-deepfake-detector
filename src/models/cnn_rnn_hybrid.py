from __future__ import annotations

import torch
from torch import nn
from torchvision import models

# CNN/RNN hybrid for frame-level deepfake detection
# A ResNet-18 backbone extracts a 7x7x512 feature map. The 49 spatial locations
# are treated as a sequence of feature tokens and passed through an LSTM before
# binary classification.

class CNNRNNSpatial(nn.Module):
    def __init__(self, hidden_size: int = 256, num_classes: int = 2) -> None:
        super().__init__()

        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )

        self.feature_size = 512
        self.spatial_dim = 7

        self.rnn = nn.LSTM(
            input_size=self.feature_size,
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        feats = self.feature_extractor(x)
        feats = feats.reshape(batch_size, self.feature_size, self.spatial_dim ** 2)
        feats = feats.permute(0, 2, 1)
        out, _ = self.rnn(feats)
        final = out[:, -1]
        return self.classifier(final)
