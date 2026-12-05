#!/usr/bin/env python3
"""
cattle_biometric.open_set_splitter — Open-Set Identity-Disjoint Splitter.

GUARANTEE: Zero identity overlap across train/val/test splits.
- Groups all images by cow_id_original before splitting.
- Uses GroupShuffleSplit to split cow identities, not individual images.
- Proven invariant: set(train_cows).isdisjoint(set(val_cows)) and
  set(train_cows).isdisjoint(set(test_cows)).
"""

from typing import List, Tuple, Set, Dict, Optional
import numpy as np
from sklearn.model_selection import GroupShuffleSplit


class OpenSetIdentityDisjointSplitter:
    """
    Splits a dataset into train/val/test such that NO cow identity appears
    in more than one split. This prevents data leakage in deep metric learning.

    Parameters
    ----------
    n_splits : int, default=3
        Number of splits to generate (train, val, test).
    random_state : int or None, default=42
        Random seed for reproducibility.
    test_size : Tuple[float, float], default=(0.2, 0.1)
        Relative sizes for val and test sets. test_size=(0.2, 0.1) means
        20% of cows → val, 10% of cows → test, remaining 70% → train.
    """

    def __init__(
        self,
        n_splits: int = 3,
        random_state: int = 42,
        test_size: Tuple[float, float] = (0.2, 0.1),
    ):
        self.n_splits = n_splits
        self.random_state = random_state
        self.test_size = test_size  # (val_ratio, test_ratio)

    def split(
        self, labels: List[str], groups: Optional[List[str]] = None
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        Split labels into train/val/test with zero identity overlap.

        Parameters
        ----------
        labels : List[str]
            List of class/cow identity strings, one per image.
            e.g., ["COW_001", "COW_001", "COW_002", ...]
        groups : List[str] or None, default=None
            If provided, used for grouping. If None, labels themselves are
            treated as group identifiers (each unique label = one cow).

        Returns
        -------
        train_ids : List[str]
            Labels belonging to train cow identities.
        val_ids : List[str]
            Labels belonging to val cow identities.
        test_ids : List[str]
            Labels belonging to test cow identities.
        """
        # Determine unique cow identities
        unique_cows = sorted(set(labels))
        n_cows = len(unique_cows)

        if groups is None:
            groups = unique_cows  # each unique cow_id is a group

        # Compute split sizes
        val_ratio, test_ratio = self.test_size
        n_test = int(n_cows * test_ratio)
        n_val = int(n_cows * val_ratio)
        n_train = n_cows - n_val - n_test

        if n_train < 1:
            raise ValueError(
                f"Too few cows for train split: {n_train} after "
                f"val={n_val} test={n_test} from {n_cows} total cows."
            )

        # Use GroupShuffleSplit to split cow identities
        gss = GroupShuffleSplit(
            n_splits=self.n_splits,
            test_size=(val_ratio + test_ratio),  # first split: train vs (val+test)
            random_state=self.random_state,
        )

        # Get the indices that are NOT in the first test split (i.e., train)
        all_indices = np.arange(n_cows)
        for train_idx, temp_idx in gss.split(all_indices, groups=groups):
            train_indices = train_idx
            temp_indices = temp_idx  # will further split into val + test
            break

        # Further split temp_indices into val and test
        # Ratio adjustment: test should be test_ratio/(val_ratio+test_ratio) of temp
        inner_test_ratio = n_test / (n_val + n_test) if (n_val + n_test) > 0 else 0.5

        gss_inner = GroupShuffleSplit(
            n_splits=1,
            test_size=inner_test_ratio,
            random_state=self.random_state + 1,
        )

        val_idx, test_idx = next(
            gss_inner.split(temp_indices, groups=[groups[i] for i in temp_indices])
        )

        # Map back to original indices
        val_indices = temp_indices[val_idx]
        test_indices = temp_indices[test_idx]

        # Sanity check: ensure no overlap
        assert len(set(train_indices) & set(val_indices)) == 0, "Train/val overlap!"
        assert len(set(train_indices) & set(test_indices)) == 0, "Train/test overlap!"

        # Map indices back to cow identity strings
        train_ids = [unique_cows[i] for i in train_indices]
        val_ids = [unique_cows[i] for i in val_indices]
        test_ids = [unique_cows[i] for i in test_indices]

        return train_ids, val_ids, test_ids

    def __call__(
        self, labels: List[str], groups: Optional[List[str]] = None
    ) -> Tuple[List[str], List[str], List[str]]:
        """Alias for .split()."""
        return self.split(labels, groups)