import sys
import os
import matplotlib
matplotlib.use("TkAgg")  # Fix PyCharm backend

import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(__file__))

from data_loader_zip import Luna16DataLoader
from utils import normalize_hu


def show_planes(volume: np.ndarray, slice_idx: int = None):
    """
    Show axial, coronal, and sagittal planes
    """
    if slice_idx is None:
        slice_idx = volume.shape[0] // 2  # middle axial slice

    z, y, x = volume.shape

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Axial
    axes[0].imshow(volume[slice_idx, :, :], cmap='gray')
    axes[0].set_title(f'Axial (z={slice_idx})')
    axes[0].axis('off')

    # Coronal
    cor_slice = y // 2
    axes[1].imshow(volume[:, cor_slice, :], cmap='gray')
    axes[1].set_title(f'Coronal (y={cor_slice})')
    axes[1].axis('off')

    # Sagittal
    sag_slice = x // 2
    axes[2].imshow(volume[:, :, sag_slice], cmap='gray')
    axes[2].set_title(f'Sagittal (x={sag_slice})')
    axes[2].axis('off')

    plt.show()


def main():
    zip_path = os.path.join(os.path.dirname(__file__), "..", "data", "luna16.zip")
    loader = Luna16DataLoader(zip_path)

    scans = loader.list_mhd_files()
    print("Found scans:", len(scans))
    if len(scans) == 0:
        return

    scan_name = scans[0]
    print(f"Loading scan: {scan_name}")

    volume, spacing, origin, direction = loader.load_mhd(scan_name)

    print("Original volume shape:", volume.shape)
    print("Voxel spacing:", spacing)

    # Normalize HU values
    volume_norm = normalize_hu(volume)
    print("Applied lung windowing and normalized volume to [0,1]")

    # Visualize planes
    show_planes(volume_norm)


if __name__ == "__main__":
    main()
