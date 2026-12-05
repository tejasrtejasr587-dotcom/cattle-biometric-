#!/usr/bin/env python3
"""Fix the GradScaler issue in test_phase12.py."""
with open("c:\\Users\\tejas\\Documents\\cow\\test_phase12.py", "r") as f:
    content = f.read()

# Replace GradScaler(device.type) with GradScaler()
old_scaler = "scaler = GradScaler(device.type)"
new_scaler = "scaler = GradScaler()"

content = content.replace(old_scaler, new_scaler)

with open("c:\\Users\\tejas\\Documents\\cow\\test_phase12.py", "w") as f:
    f.write(content)

print("Fixed GradScaler issue")