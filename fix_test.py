#!/usr/bin/env python3
"""Fix test_phase12.py issues."""
import re

with open("c:\\Users\\tejas\\Documents\\cow\\test_phase12.py", "r") as f:
    content = f.read()

# Fix 1: efficientnet_v2_s -> efficientnetv2_s
content = content.replace('"efficientnet_v2_s"', '"efficientnetv2_s"')

# Fix 2: Add 'import albumentations as A' to the field augmentation test method
# Find the test_train_transform_returns_tensor method and add the import
old_method = """class TestFieldAugmentationPipeline:\n    def test_train_transform_returns_tensor(self):\n        from cattle_biometric.field_augmentation import get_train_transform, get_val_transform\n        train_tfms = get_train_transform(input_size=224)\n        val_tfms = get_val_transform(input_size=224)\n        assert isinstance(train_tfms, A.Compose)"""

new_method = """class TestFieldAugmentationPipeline:\n    def test_train_transform_returns_tensor(self):\n        from cattle_biometric.field_augmentation import get_train_transform, get_val_transform\n        import albumentations as A\n        train_tfms = get_train_transform(input_size=224)\n        val_tfms = get_val_transform(input_size=224)\n        assert isinstance(train_tfms, A.Compose)"""

content = content.replace(old_method, new_method)

with open("c:\\Users\\tejas\\Documents\\cow\\test_phase12.py", "w") as f:
    f.write(content)

print("Fixed test_phase12.py")