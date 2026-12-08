"""1D Residual CNN and Plain CNN ablation architectures for 500-step numeric signals."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock1D(nn.Module):
    """Two-layer 1D convolutional block with optional residual skip connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dropout: float = 0.1,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.use_residual = use_residual

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        if use_residual:
            if in_channels != out_channels:
                self.shortcut: nn.Module = nn.Sequential(
                    nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm1d(out_channels),
                )
            else:
                self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Identity()

        self.act_out = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        if self.use_residual:
            out = out + self.shortcut(x)
        return self.act_out(out)


class SignalCNN1D(nn.Module):
    """Three-block 1D CNN with Global Average Pooling (Residual or Plain ablation)."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        channels: tuple[int, int, int] = (64, 128, 128),
        kernel_sizes: tuple[int, int, int] = (9, 5, 3),
        dropout: float = 0.15,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        self.use_residual = use_residual
        self.config = {
            "in_channels": in_channels,
            "num_classes": num_classes,
            "channels": list(channels),
            "kernel_sizes": list(kernel_sizes),
            "dropout": dropout,
            "use_residual": use_residual,
        }

        c1, c2, c3 = channels
        k1, k2, k3 = kernel_sizes
        self.block1 = ConvBlock1D(in_channels, c1, kernel_size=k1, dropout=dropout, use_residual=use_residual)
        self.block2 = ConvBlock1D(c1, c2, kernel_size=k2, dropout=dropout, use_residual=use_residual)
        self.block3 = ConvBlock1D(c2, c3, kernel_size=k3, dropout=dropout, use_residual=use_residual)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(c3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expected shape: (batch, 1, 500)
        h = self.block1(x)
        h = self.block2(h)
        h = self.block3(h)
        pooled = self.gap(h).squeeze(-1)
        return self.classifier(pooled)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_residual_cnn_1d(
    channels: tuple[int, int, int] = (64, 128, 128),
    kernel_sizes: tuple[int, int, int] = (9, 5, 3),
    dropout: float = 0.15,
) -> SignalCNN1D:
    """Instantiate the primary 3-block Residual CNN 1D model."""
    return SignalCNN1D(
        in_channels=1,
        num_classes=2,
        channels=channels,
        kernel_sizes=kernel_sizes,
        dropout=dropout,
        use_residual=True,
    )


def build_plain_cnn_1d(
    channels: tuple[int, int, int] = (64, 128, 128),
    kernel_sizes: tuple[int, int, int] = (9, 5, 3),
    dropout: float = 0.15,
) -> SignalCNN1D:
    """Instantiate the ablation 3-block Plain CNN 1D without skip connections."""
    return SignalCNN1D(
        in_channels=1,
        num_classes=2,
        channels=channels,
        kernel_sizes=kernel_sizes,
        dropout=dropout,
        use_residual=False,
    )
