# ARCHITECTURAL DESIGN — Phase 1 & 2

## 1. Data & Tensor Flow Map

| Stage | Tensor | Shape | Dtype | Device |
|-------|--------|-------|-------|--------|
| Raw input | face_crop / muzzle_crop | [H,W,3] | uint8 | CPU |
| After preprocess | face_tensor / muzzle_tensor | [3,224,224] | float32 | CPU |
| After EfficientNetV2-S backbone | embed | [B,1280] | float32 | CPU/GPU |
| After L2 normalize | embed_norm | [B,1280] | float32 | CPU/GPU |
| Muzzle SpatialAttention output | muzzle_attended | [B,1280] | float32 | CPU/GPU |

## 2. API & Library Signatures (Pinned)

- torch 2.3.0: `torch.nn.Module`, `torch.optim.AdamW`, `torch.cuda.amp.autocast`
- timm 1.0.9: `timm.create_model('efficientnet_v2_s', pretrained=True, num_classes=512)`
- pytorch-metric-learning 2.1.0: `from pytorch_metric_learning.losses import ArcFaceLoss`
- albumentations 1.4.2: `A.Compose`, `A.CoarseDropout`, `ToTensorV2`
- pyyaml 6.0: `yaml.safe_load`

## 3. Failure-Mode Audit (6 items)

1. Missing muzzle detection → dynamic weight fallback, graceful RECAPTURE_REQUIRED
2. NaN/Inf under AMP → gradient clipping + nancheck + grad_scaler
3. Batch size = 1 → LayerNorm/GroupNorm handles it; no batch-stat-dependent layers
4. Data leakage → Open-Set Identity-Disjoint Splitter groups by cow_id before split
5. Coat color confounding → SpatialAttention + tight muzzle crop + HSV augmentations
6. Heavy muzzle occlusion → CoarseDropout training + dynamic w1/w2 adjustment at inference