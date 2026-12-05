#!/usr/bin/env python3
"""cattle_biometric.arcface_head — ArcFace Loss Head."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceLoss(nn.Module):
    """ArcFace (Additive Angular Margin Loss) for deep metric learning."""

    def __init__(self, in_features: int, out_features: int, s: float = 30.0, m: float = 0.5, easy_margin: bool = False):
        super().__init__()
        self.s = s
        self.m = m
        self.easy_margin = easy_margin
        # Register margin/scale as buffer tensors to ensure they're on the right device
        # and to avoid torch.cos()/torch.sin() receiving Python floats during forward
        self.register_buffer('cos_m', torch.cos(torch.tensor(m, dtype=torch.float32)))
        self.register_buffer('sin_m', torch.sin(torch.tensor(m, dtype=torch.float32)))
        self.register_buffer('cos_s', torch.cos(torch.tensor(s, dtype=torch.float32)))
        self.register_buffer('sin_s', torch.sin(torch.tensor(s, dtype=torch.float32)))
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=1.0)
        self.weight.data = F.normalize(self.weight, p=2, dim=1)

    def forward(self, input: torch.Tensor, label: torch.Tensor):
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        sine = torch.sqrt((1.0 - torch.pow(cosine, 2)).clamp(0, 1))
        # Use buffer tensors for margin computation
        cos_theta_m = cosine * self.cos_m - sine * self.sin_m
        if self.easy_margin:
            cos_theta_m = torch.where(cosine > 0, cos_theta_m, cosine)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        output = cosine * (1.0 - one_hot) + cos_theta_m * one_hot
        output *= self.s  # self.s is a buffer tensor
        loss = F.cross_entropy(output, label)
        return loss, output