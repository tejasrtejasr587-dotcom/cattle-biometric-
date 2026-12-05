#!/usr/bin/env python3
"""
cattle_biometric.field_augmentation — Field-Ready Augmentation Pipeline.

Uses Albumentations for random motion blur, brightness/contrast jitter,
slight rotations, and CoarseDropout (simulating mud, saliva, hay on muzzle).

Default weights: w_muzzle=0.7, w_face=0.3 (Stage 3 fusion prioritizing
permanent muzzle dermatoglyphics).
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Tuple


def get_train_transform(input_size: int = 224) -> A.Compose:
    """
    Training augmentation pipeline with field-ready randomizations.

    Order matters: augmentations BEFORE normalize. CoarseDropout simulates
    mud/saliva/hay occlusion on the muzzle. Random Erasing simulates
    variable lighting/blockage.

    Returns
    -------
    A.Compose
        Albumentations compose object that accepts numpy image [H,W,C]
        and returns [3,H,W] float32 tensor.
    """
    train_transform = A.Compose(
        [
            A.Resize(input_size, input_size),
            # Random rotations / flips for viewpoint variation
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.5
            ),
            # Lighting/color jitter — simulate variable barn lighting,
            # coat color shifts, etc.
            A.RandomBrightnessContrast(
                contrast_limit=0.2, brightness_limit=0.2, p=0.5
            ),
            A.HueSaturationValue(
                hue_limit=0.1, sat_limit=0.1, val_limit=0.1, p=0.3
            ),
            # CoarseDropout: simulates mud, saliva, hay sticking to muzzle
            A.CoarseDropout(
                max_holes=8,
                max_height=int(0.2 * input_size),
                max_width=int(0.2 * input_size),
                min_holes=1,
                min_height=int(0.05 * input_size),
                min_width=int(0.05 * input_size),
                p=0.5,
            ),
            # Random Erasing: simulates temporary blockage, dirt patches
            A.RandomGamma(p=0.2),
            A.GaussNoise(p=0.1),
            # Convert to float [0,1] then ImageNet-normalize
            A.ToFloat(max_value=1.0),
            A.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2(),  # -> torch.float32 [3,H,W]
        ],
        additional_targets={}
    )
    return train_transform


def get_val_transform(input_size: int = 224) -> A.Compose:
    """
    Validation transformation — no random augmentations.

    Only resize + normalize + to tensor. Deterministic.
    """
    val_transform = A.Compose(
        [
            A.Resize(input_size, input_size),
            A.ToFloat(max_value=1.0),
            A.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2(),
        ],
        additional_targets={}
    )
    return val_transform