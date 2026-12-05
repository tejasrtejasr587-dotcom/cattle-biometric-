#!/usr/bin/env python3
"""Fix test_phase12.py: use m=s and s=30.0 kwargs."""
with open("c:\\Users\\tejas\\Documents\\cow\\test_phase12.py", "r") as f:
    content = f.read()

# Replace margin=0.5, scale=30.0 with m=0.5, s=30.0
content = content.replace('arcface = ArcFaceLoss(embedding_dim, n_classes, margin=0.5, scale=30.0)', 
                          'arcface = ArcFaceLoss(embedding_dim, n_classes, m=0.5, s=30.0)')

with open("c:\\Users\\tejas\\Documents\\cow\\test_phase12.py", "w") as f:
    f.write(content)

print("Fixed ArcFaceLoss kwargs")