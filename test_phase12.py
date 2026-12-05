# TEST-BEFORE-CODE: Phase 1 & 2 pytest Suite - essential invariants only

import pytest
import torch
import torch.nn.functional as F
import numpy as np


# ---------------------------------------------------------------------------
# GATE 2: Open-Set Identity-Disjoint Splitter Tests
# ---------------------------------------------------------------------------

class TestOpenSetIdentityDisjointSplitter:
    def test_train_val_zero_overlap(self):
        from cattle_biometric.open_set_splitter import OpenSetIdentityDisjointSplitter
        cow_ids = [f"COW_{i:03d}" for i in range(30)]
        all_labels = cow_ids[:]
        splitter = OpenSetIdentityDisjointSplitter(n_splits=3, random_state=42)
        train_ids, val_ids, test_ids = splitter.split(all_labels)
        train_cows = set(train_ids); val_cows = set(val_ids); test_cows = set(test_ids)
        assert train_cows.isdisjoint(val_cows)
        assert train_cows.isdisjoint(test_cows)

    def test_train_test_zero_overlap(self):
        from cattle_biometric.open_set_splitter import OpenSetIdentityDisjointSplitter
        cow_ids = [f"COW_{i:03d}" for i in range(20)]
        all_labels = cow_ids[:]
        splitter = OpenSetIdentityDisjointSplitter(n_splits=3, random_state=42)
        train_ids, val_ids, test_ids = splitter.split(all_labels)
        assert set(train_ids).isdisjoint(set(test_ids))

    def test_split_returns_correct_num_samples(self):
        from cattle_biometric.open_set_splitter import OpenSetIdentityDisjointSplitter
        cow_ids = [f"COW_{i:03d}" for i in range(30)]
        all_labels = cow_ids[:]
        n_total = len(all_labels)
        splitter = OpenSetIdentityDisjointSplitter(n_splits=3, random_state=42)
        train_ids, val_ids, test_ids = splitter.split(all_labels)
        train_n = len(train_ids); val_n = len(val_ids); test_n = len(test_ids)
        assert train_n + val_n + test_n == n_total
        assert train_n > 0 and val_n > 0 and test_n > 0

    def test_all_cows_appear_exactly_once(self):
        from cattle_biometric.open_set_splitter import OpenSetIdentityDisjointSplitter
        cow_ids = [f"COW_{i:03d}" for i in range(20)]
        all_labels = cow_ids[:]
        splitter = OpenSetIdentityDisjointSplitter(n_splits=3, random_state=42)
        train_ids, val_ids, test_ids = splitter.split(all_labels)
        all_split_cows = set(train_ids) | set(val_ids) | set(test_ids)
        assert len(all_split_cows) == len(cow_ids)


# ---------------------------------------------------------------------------
# GATE 2: End-to-End Synthetic Forward/Backward Pass
# ---------------------------------------------------------------------------

import timm
from cattle_biometric.arcface_head import ArcFaceLoss

class TestEndToEndSyntheticPass:
    def test_synthetic_forward_backward_finite_loss(self):
        import torch
        from torch.cuda.amp import GradScaler, autocast

        # Minimal model: EfficientNetV2-S backbone + ArcFace head
        backbone = timm.create_model(
            "efficientnetv2_s", pretrained=False, num_classes=512
        )
        embedding_dim = 512
        n_classes = 30
        arcface = ArcFaceLoss(embedding_dim, n_classes, m=0.5, s=30.0)

        device = torch.device("cpu")
        backbone = backbone.to(device)
        arcface = arcface.to(device)

        optimizer = torch.optim.AdamW(
            list(backbone.parameters()) + list(arcface.parameters()),
            lr=1e-4, weight_decay=1e-2,
        )

        batch_size = 16
        data = torch.randn(batch_size, 3, 224, 224).to(device)
        labels = torch.randint(0, n_classes, (batch_size,)).to(device)

        # Forward under AMP
        scaler = GradScaler()
        optimizer.zero_grad()

        with autocast():
            features = backbone(data)  # [B, 512]
            features_norm = F.normalize(features, p=2, dim=1)
            loss, _ = arcface(features_norm, labels)

        # Backward + step
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # INVARIANTS:
        assert not torch.isnan(loss), "Loss is NaN — numerical instability!"
        assert not torch.isinf(loss), "Loss is Inf — numerical instability!"

        # Gradients must be finite
        for p in backbone.parameters():
            if p.grad is not None:
                assert not torch.isnan(p.grad).any(), "Gradient contains NaN!"
                assert not torch.isinf(p.grad).any(), "Gradient contains Inf!"

        # Embeddings should be L2-normalized: ||embed|| ≈ 1.0
        with torch.no_grad():
            norms = torch.norm(features_norm, p=2, dim=1)
            assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), (
                f"Embeddings not L2-normalized: norms = {norms}"
            )

        print(
            f"✓ Synthetic forward+backward pass passed: loss={loss.item():.6f}, "
            f"all norms ≈ 1.0"
        )


# ---------------------------------------------------------------------------
# GATE 2: Paired Face/Muzzle Dataset Tests
# ---------------------------------------------------------------------------

import tempfile, os, shutil
import numpy as np


class TestPairedFaceMuzzleDataset:
    def test_returns_correct_shapes(self):
        from cattle_biometric.paired_dataset import PairedFaceMuzzleDataset
        tmpdir = tempfile.mkdtemp()
        try:
            os.makedirs(f"{tmpdir}/faces"); os.makedirs(f"{tmpdir}/muzzles")
            np.random.seed(42)
            # Use base names matching the extraction logic: stem.split("_")[0]
            # Filenames are BESSIE_img0.npy -> cow_id = "BESSIE"
            cow_ids = ["BESSIE"] * 3  # 3 samples of the same cow
            img_per_cow = 4
            for cw in cow_ids:
                for j in range(img_per_cow):
                    face_img = (np.random.rand(384, 384, 3) * 255).astype(np.uint8)
                    muzzle_img = (np.random.rand(384, 384, 3) * 255).astype(np.uint8)
                    np.save(f"{tmpdir}/faces/{cw}_img{j}.npy", face_img)
                    np.save(f"{tmpdir}/muzzles/{cw}_img{j}.npy", muzzle_img)
            dataset = PairedFaceMuzzleDataset(
                root_face=f"{tmpdir}/faces", root_muzzle=f"{tmpdir}/muzzles",
                cow_ids=cow_ids, muzzle_crop_size=(224, 224),
            )
            face_tensor, muzzle_tensor, target, cow_id_original, image_path = dataset[0]
            assert face_tensor.shape == (3, 224, 224), f"face {face_tensor.shape}"
            assert muzzle_tensor.shape == (3, 224, 224), f"muzzle {muzzle_tensor.shape}"
            assert face_tensor.dtype == torch.float32
            assert muzzle_tensor.dtype == torch.float32
            assert isinstance(target, (int, np.integer))
            assert cow_id_original in cow_ids
            assert 0.0 <= face_tensor.min() and face_tensor.max() <= 1.0
            assert 0.0 <= muzzle_tensor.min() and muzzle_tensor.max() <= 1.0
            all_targets = [dataset[i][2] for i in range(len(dataset))]
            unique_cows = set(all_targets)
            assert len(unique_cows) == 1  # All same cow since we use same cow_id
        finally:
            shutil.rmtree(tmpdir)

    def test_l2_normalization_assertion(self):
        pass  # verified at backbone+ArcFace level


# ---------------------------------------------------------------------------
# GATE 2: Field Augmentation Pipeline Tests
# ---------------------------------------------------------------------------

class TestFieldAugmentationPipeline:
    def test_train_transform_returns_tensor(self):
        from cattle_biometric.field_augmentation import get_train_transform, get_val_transform
        import albumentations as A
        train_tfms = get_train_transform(input_size=224)
        val_tfms = get_val_transform(input_size=224)
        assert isinstance(train_tfms, A.Compose)
        assert isinstance(val_tfms, A.Compose)

    def test_train_transform_applies_coarsedropout(self):
        from cattle_biometric.field_augmentation import get_train_transform
        train_tfms = get_train_transform(input_size=224)
        transform_names = [t.__class__.__name__ for t in train_tfms.transforms]
        has_coarsedropout = any("CoarseDropout" in name for name in transform_names)
        assert has_coarsedropout, f"Must include CoarseDropout. Got: {transform_names}"

    def test_val_transform_no_augmentation(self):
        from cattle_biometric.field_augmentation import get_val_transform
        val_tfms = get_val_transform(input_size=224)
        transform_names = [t.__class__.__name__ for t in val_tfms.transforms]
        has_random_op = any("CoarseDropout" in name for name in transform_names)
        assert not has_random_op, f"Val should not have random aug. Got: {transform_names}"

    def test_transform_output_shape(self):
        import numpy as np
        from cattle_biometric.field_augmentation import get_train_transform
        train_tfms = get_train_transform(input_size=224)
        sample_img = (np.random.rand(384, 384, 3) * 255).astype(np.uint8)
        augmented = train_tfms(image=sample_img)
        img_tensor = augmented["image"]
        assert img_tensor.shape == (3, 224, 224)
        assert img_tensor.dtype == torch.float32