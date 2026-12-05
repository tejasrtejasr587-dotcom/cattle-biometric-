#!/usr/bin/env python3
"""Verify that all Phase 1&2 modules import correctly."""
import sys
import os
import torch  # ADD THIS

sys.path.insert(0, r"c:\Users\tejas\Documents\cow")

print("=" * 60)
print("VERIFYING Phase 1 & 2 IMPORTS")
print("=" * 60)

# 1. Config
try:
    from cattle_biometric.config import get_config, DEFAULTS
    cfg = get_config()
    print("[OK] config module — get_config() works")
    print(f"     Defaults keys: {list(DEFAULTS.keys())[:5]}...")
except Exception as e:
    print(f"[FAIL] config module: {e}")

# 2. Open-set splitter
try:
    from cattle_biometric.open_set_splitter import OpenSetIdentityDisjointSplitter
    splitter = OpenSetIdentityDisjointSplitter(n_splits=3, random_state=42)
    print("[OK] open_set_splitter module — OpenSetIdentityDisjointSplitter instantiated")
except Exception as e:
    print(f"[FAIL] open_set_splitter module: {e}")

# 3. Paired dataset
try:
    from cattle_biometric.paired_dataset import PairedFaceMuzzleDataset
    print("[OK] paired_dataset module — PairedFaceMuzzleDataset imported")
except Exception as e:
    print(f"[FAIL] paired_dataset module: {e}")

# 4. Field augmentation
try:
    from cattle_biometric.field_augmentation import get_train_transform, get_val_transform
    tt = get_train_transform(input_size=224)
    vt = get_val_transform(input_size=224)
    import albumentations as A
    assert isinstance(tt, A.Compose), "Train transform not A.Compose"
    assert isinstance(vt, A.Compose), "Val transform not A.Compose"
    print("[OK] field_augmentation module — transforms returned correctly")
except Exception as e:
    print(f"[FAIL] field_augmentation module: {e}")

# 5. SpatialAttention
try:
    from cattle_biometric.spatial_attention import SpatialAttention
    sa = SpatialAttention(in_channels=1280)
    x = torch.randn(2, 1280, 7, 7)
    y = sa(x)
    assert y.shape == x.shape, f"Shape mismatch: {y.shape} vs {x.shape}"
    print("[OK] spatial_attention module — forward pass shape preserved")
except Exception as e:
    print(f"[FAIL] spatial_attention module: {e}")

# 6. ArcFace head
try:
    from cattle_biometric.arcface_head import ArcFaceLoss
    af = ArcFaceLoss(in_features=512, out_features=30)
    features = torch.randn(16, 512)
    labels = torch.randint(0, 30, (16,))
    loss, logits = af(features, labels)
    assert not torch.isnan(loss), "Loss is NaN"
    assert logits.shape == (16, 30), f"Logits shape: {logits.shape}"
    print("[OK] arcface_head module — forward pass successful, loss finite")
except Exception as e:
    print(f"[FAIL] arcface_head module: {e}")

print("=" * 60)
print("IMPORT VERIFICATION COMPLETE")
print("=" * 60)