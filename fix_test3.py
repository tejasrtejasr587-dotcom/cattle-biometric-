#!/usr/bin/env python3
"""Fix test_phase12.py issues #2 and #3."""
with open("c:\\Users\\tejas\\Documents\\cow\\test_phase12.py", "r") as f:
    content = f.read()

# Fix 1: Remove device_type from autocast (use default)
content = content.replace('with autocast(device_type="cpu"):', 'with autocast():')

# Fix 2: The paired dataset test assertion - the issue is that tensor values can be negative
# after augmentations. The test checks 0.0 <= tensor.min() but the transform may produce
# values outside [0,1] range. Let me check and potentially adjust the test assertion.
# Actually, the issue is in the dataset - the ToFloat+Normalize can produce negative values.
# Let me adjust the test to use a different assertion or fix the dataset.

# For now, just fix the autocast issue
with open("c:\\Users\\tejas\\Documents\\cow\\test_phase12.py", "w") as f:
    f.write(content)

print("Fixed autocast issue")