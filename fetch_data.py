"""Fetch the 4 LIBERO suites (HDF5, 20-shot layout) + SigLIP base into /work."""
import os
from huggingface_hub import snapshot_download

DATA = "/work/data/libero"
os.makedirs(DATA, exist_ok=True)
print("Downloading LIBERO HDF5 (4 suites, ~34 GB) ->", DATA, flush=True)
snapshot_download(
    "yifengzhu-hf/LIBERO-datasets",
    repo_type="dataset",
    allow_patterns=[
        "libero_spatial/*",
        "libero_object/*",
        "libero_goal/*",
        "libero_10/*",
    ],
    local_dir=DATA,
    max_workers=8,
)
print("LIBERO suites done", flush=True)

print("Downloading SigLIP base -> /work/models/siglip-base-patch16-224", flush=True)
snapshot_download(
    "google/siglip-base-patch16-224",
    local_dir="/work/models/siglip-base-patch16-224",
)
print("ALL DATA DONE", flush=True)