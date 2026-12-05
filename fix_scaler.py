#!/usr/bin/env python3
import torch
from torch.cuda.amp import GradScaler

# Test GradScaler with no args
s = GradScaler()
print("GradScaler OK, args OK")

# Test with device_type
try:
    s2 = GradScaler(device_type="cpu")
    print("GradScaler with device_type OK")
except TypeError as e:
    print(f"GradScaler with device_type FAILED: {e}")

# Test with device
try:
    s3 = GradScaler(device=torch.device("cpu"))
    print("GradScaler with device OK")
except TypeError as e:
    print(f"GradScaler with device FAILED: {e}")