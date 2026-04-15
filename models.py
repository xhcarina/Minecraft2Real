"""CycleGAN model definitions (must match training code)."""

import torch.nn as nn


class ResidualBlock(nn.Module):
    """Single residual block with reflection padding, instance norm, and dropout."""

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(num_features, num_features, 3),
            nn.InstanceNorm2d(num_features),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(0.2)
        self.conv2 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(num_features, num_features, 3),
            nn.InstanceNorm2d(num_features),
        )

    def forward(self, x):
        return x + self.conv2(self.dropout(self.conv1(x)))


class Generator(nn.Module):
    """CycleGAN generator: encoder → residual blocks → decoder."""

    def __init__(self, num_res: int = 9) -> None:
        super().__init__()
        self.encoder1 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(3, 64, 7, 2, 0),
            nn.InstanceNorm2d(64),
            nn.ReLU(),
        )
        self.encoder2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.InstanceNorm2d(128),
            nn.ReLU(),
        )
        self.encoder3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, 2, 1),
            nn.InstanceNorm2d(256),
            nn.ReLU(),
        )
        self.res = nn.Sequential(*[ResidualBlock(256) for _ in range(num_res)])
        self.decoder1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(256, 128, 3, 1, 0),
            nn.InstanceNorm2d(128),
            nn.ReLU(),
        )
        self.decoder2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(128, 64, 3, 1, 0),
            nn.InstanceNorm2d(64),
            nn.ReLU(),
        )
        self.decoder3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, 3, 7, 1, 0),
            nn.InstanceNorm2d(3),
            nn.Tanh(),
        )

    def forward(self, x):
        x = self.encoder1(x)
        x = self.encoder2(x)
        x = self.encoder3(x)
        x = self.res(x)
        x = self.decoder1(x)
        x = self.decoder2(x)
        x = self.decoder3(x)
        return x
