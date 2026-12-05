#!/usr/bin/env python3
import timm
import torch

# Try creating efficientnetv2_s
try:
    m = timm.create_model('efficientnetv2_s', pretrained=False, num_classes=512)
    x = torch.randn(2, 3, 224, 224)
    print("efficientnetv2_s OK, output shape:", m(x).shape)
except Exception as e:
    print("efficientnetv2_s FAILED:", e)

# Try tf_efficientnetv2_s
try:
    m = timm.create_model('tf_efficientnetv2_s', pretrained=False, num_classes=512)
    x = torch.randn(2, 3, 224, 224)
    print("tf_efficientnetv2_s OK, output shape:", m(x).shape)
except Exception as e:
    print("tf_efficientnetv2_s FAILED:", e)