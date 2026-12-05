#!/usr/bin/env python3
"""Debug the paired dataset IndexError."""
import sys
sys.path.insert(0, r"c:\Users\tejas\Documents\cow")

import os
import tempfile
import numpy as np
from cattle_biometric.paired_dataset import PairedFaceMuzzleDataset

tmpdir = tempfile.mkdtemp()
print(f"Temp dir: {tmpdir}")

try:
    os.makedirs(f"{tmpdir}/faces")
    os.makedirs(f"{tmpdir}/muzzles")
    
    np.random.seed(42)
    cow_ids = ["BESSIE_0", "BESSIE_1", "BESSIE_2"]
    img_per_cow = 4
    
    for cw in cow_ids:
        for j in range(img_per_cow):
            face_img = (np.random.rand(384, 384, 3) * 255).astype(np.uint8)
            muzzle_img = (np.random.rand(384, 384, 3) * 255).astype(np.uint8)
            np.save(f"{tmpdir}/faces/{cw}_img{j}.npy", face_img)
            np.save(f"{tmpdir}/muzzles/{cw}_img{j}.npy", muzzle_img)
    
    print("Files saved. Checking...")
    
    # List saved files
    face_files = os.listdir(f"{tmpdir}/faces")
    muzzle_files = os.listdir(f"{tmpdir}/muzzles")
    print(f"Face files: {face_files}")
    print(f"Muzzle files: {muzzle_files}")
    
    # Try creating dataset WITHOUT cow_ids (let it find common ones)
    dataset = PairedFaceMuzzleDataset(
        root_face=f"{tmpdir}/faces",
        root_muzzle=f"{tmpdir}/muzzles",
        muzzle_crop_size=(224, 224),
    )
    print(f"Dataset length: {len(dataset)}")
    print(f"Samples: {dataset.samples[:3]}")
    
    # Try getting first item
    face_tensor, muzzle_tensor, target, cow_id_original, image_path = dataset[0]
    print(f"SUCCESS: face={face_tensor.shape}, muzzle={muzzle_tensor.shape}, target={target}, cow={cow_id_original}")
    
except Exception as e:
    print(f"ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
finally:
    import shutil
    shutil.rmtree(tmpdir)