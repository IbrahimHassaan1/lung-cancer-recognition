import numpy as np
import random
import torch
import os
def print_volume_info(volume, spacing):
    print("Volume shape (z, y, x):", volume.shape)
    print("Voxel spacing:", spacing)
    print("Depth slices:", volume.shape[0])
    print("Image resolution:", volume.shape[1:])

# simple augmentations
def random_flip_numpy(arr):
    # arr shape (C, D, H, W)
    if random.random() < 0.5:
        arr = arr[..., ::-1]  # flip W
    if random.random() < 0.5:
        arr = arr[..., ::-1, :]  # incorrect indexing above: use explicit axes
    # safer:
    if random.random() < 0.5:
        arr = np.flip(arr, axis=2).copy()  # flip H
    if random.random() < 0.5:
        arr = np.flip(arr, axis=3).copy()  # flip W
    if random.random() < 0.5:
        arr = np.flip(arr, axis=1).copy()  # flip D
    return arr




def normalize_hu(volume: np.ndarray, hu_min: int = -1000, hu_max: int = 400) -> np.ndarray:
    """
    Apply lung windowing: clip HU values and normalize to 0-1
    Args:
        volume: np.ndarray, original CT volume
        hu_min: lower bound in Hounsfield Units
        hu_max: upper bound in Hounsfield Units
    Returns:
        Normalized float32 volume [0,1]
    """
    volume = np.clip(volume, hu_min, hu_max)
    volume = (volume - hu_min) / (hu_max - hu_min)
    return volume.astype(np.float32)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def save_checkpoint(state, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    torch.save(state, filename)

def load_checkpoint(filename, model, optimizer=None, map_location=None):
    ckpt = torch.load(filename, map_location=map_location)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt