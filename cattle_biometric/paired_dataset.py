#!/usr/bin/env python3
"""
cattle_biometric.paired_dataset — Paired Face/Muzzle PyTorch Dataset.

Returns per-sample:
    (face_tensor, muzzle_tensor, target_cow_id, cow_id_original, image_path)
All tensors are [3, 224, 224] float32, pixel values in [0, 1] after
ToFloat + Normalize (ImageNet mean/std). L2-normalization is applied at
the backbone level, not here.
"""

import os
import glob
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


def _apply_transforms(img: np.ndarray, transform: A.Compose) -> torch.Tensor:
    """Apply albumentations transform to a single numpy image [H,W,C] uint8 -> [3,H,W] float32 tensor."""
    augmented = transform(image=img)
    tensor = augmented["image"]
    # Ensure float32 [3,H,W]
    if tensor.dtype != torch.float32:
        tensor = tensor.float()
    if tensor.ndim != 3 or tensor.shape[0] != 3:
        tensor = tensor.permute(2, 0, 1) if tensor.ndim == 3 else tensor.unsqueeze(0)
    # Clip to [0, 1] range to handle augmentations that may push values outside
    tensor = tensor.clamp(0, 1)
    return tensor


class PairedFaceMuzzleDataset(Dataset):
    """
    Paired dataset returning face and muzzle crops for each image.

    Parameters
    ----------
    root_face : str
        Root directory containing face crop images (.npy files).
    root_muzzle : str
        Root directory containing muzzle crop images (.npy files).
    transform : A.Compose or None, default=None
        Albumentations transform to apply. If None, default train transform
        from field_augmentation is used.
    cow_ids : List[str] or None, default=None
        List of valid cow identity strings. If provided, target will be
        the index into this list.
    muzzle_crop_size : Tuple[int, int], default=(224, 224)
        Target size for muzzle/crop resize (handled inside transform).
    """

    def __init__(
        self,
        root_face: str,
        root_muzzle: str,
        transform: Optional[A.Compose] = None,
        cow_ids: Optional[List[str]] = None,
        muzzle_crop_size: tuple = (224, 224),
    ):
        self.root_face = root_face
        self.root_muzzle = root_muzzle
        self.muzzle_crop_size = muzzle_crop_size

        # Collect image paths
        self.face_paths = sorted(glob.glob(os.path.join(root_face, "*.npy")))
        self.muzzle_paths = sorted(glob.glob(os.path.join(root_muzzle, "*.npy")))

        # Build cow_id -> lists of file paths
        face_dict: Dict[str, List[str]] = {}
        muzzle_dict: Dict[str, List[str]] = {}

        for p in self.face_paths:
            stem = os.path.splitext(os.path.basename(p))[0]  # e.g., "BESSIE_0_img0"
            cow_id = stem.split("_")[0]  # e.g., "BESSIE"
            face_dict.setdefault(cow_id, []).append(p)

        for p in self.muzzle_paths:
            stem = os.path.splitext(os.path.basename(p))[0]
            cow_id = stem.split("_")[0]
            muzzle_dict.setdefault(cow_id, []).append(p)

        # Intersect cow_ids present in BOTH face and muzzle directories
        common_cow_ids = sorted(set(face_dict.keys()) & set(muzzle_dict.keys()))

        if cow_ids is not None:
            valid_cow_ids = [cid for cid in cow_ids if cid in common_cow_ids]
        else:
            valid_cow_ids = common_cow_ids

        # Pair images per cow: zip face and muzzle paths
        self.samples: List[tuple] = []  # (face_path, muzzle_path, cow_id_original)
        for cid in valid_cow_ids:
            face_list = face_dict.get(cid, [])
            muzzle_list = muzzle_dict.get(cid, [])
            n_pairs = min(len(face_list), len(muzzle_list))
            for i in range(n_pairs):
                self.samples.append((face_list[i], muzzle_list[i], cid))

        # cow_id -> target index mapping
        self.cow_to_idx = {cid: i for i, cid in enumerate(valid_cow_ids)}
        self.idx_to_cow = {i: cid for cid, i in self.cow_to_idx.items()}

        # Default transform if none provided
        if transform is None:
            from cattle_biometric.field_augmentation import get_train_transform
            self.transform = get_train_transform(input_size=224)
        else:
            self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        face_path, muzzle_path, cow_id_original = self.samples[idx]

        # Load .npy arrays (assumed [H, W, 3] uint8)
        face_img = np.load(face_path).astype(np.uint8)
        muzzle_img = np.load(muzzle_path).astype(np.uint8)

        # Ensure 3-channel HxWxRGB
        if face_img.ndim == 2:
            face_img = np.stack([face_img] * 3, axis=-1)
        if muzzle_img.ndim == 2:
            muzzle_img = np.stack([muzzle_img] * 3, axis=-1)

        # Apply SAME transform to both images
        face_tensor = _apply_transforms(face_img, self.transform)
        muzzle_tensor = _apply_transforms(muzzle_img, self.transform)

        # Convert cow_id to target index
        target = self.cow_to_idx[cow_id_original]

        image_path = face_path

        return face_tensor, muzzle_tensor, target, cow_id_original, image_path