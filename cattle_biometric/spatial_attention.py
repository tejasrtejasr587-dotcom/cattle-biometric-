#!/usr/bin/env python3
"""
cattle_biometric.spatial_attention — Spatial Attention Module for Muzzle Branch.

Enhances fine skin-texture features (ridges, grooves, pores) while
suppressing lighting variation and coat color influence.

Input:  [B, 1280, H/14, W/14] from EfficientNetV2 feature extractor
Output: [B, 1280, H/14, W/14] after sigmoid gating + element-wise multiply
"""

import torch
import torch.nn as nn


class SpatialAttention(nn.Module):
    """
    Spatial attention module that learns to weight important skin-texture
    regions in the muzzle feature map.

    The module uses a 1x1 convolution to reduce channel dimensionality,
    followed by average pooling and a sigmoid to produce a gate map.

    Parameters
    ----------
    in_channels : int
        Number of input channels (EfficientNetV2-S feature dim = 1280).
    reduction : int, default=8
        Channel reduction ratio for the MLP hidden layer.
    """

    def __init__(self, in_channels: int = 1280, reduction: int = 8):
        super(SpatialAttention, self).__init__()
        self.mlp = nn.Sequential(
            # 1x1 conv to reduce channels
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            # Global squeeze via adaptive avg pool
            nn.AdaptiveAvgPool2d(1),
            # FC-style expansion back to channel attention
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply spatial attention gating.

        Parameters
        ----------
        x : torch.Tensor
            Feature map from backbone, shape [B, in_channels, H, W]
            e.g., [B, 1280, 7, 7] from EfficientNetV2-S output before GAP.

        Returns
        -------
        torch.Tensor
            Gated feature map, same shape as input.
        """
        # Generate attention map: [B, in_channels, 1, 1] -> [B, in_channels, H, W] via broadcast
        attention_map = self.mlp(x)
        # Element-wise multiply: focus on salient regions, suppress others
        x_gated = x * attention_map
        return x_gated