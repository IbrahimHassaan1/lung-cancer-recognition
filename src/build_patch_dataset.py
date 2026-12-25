import os
import numpy as np
from typing import List, Tuple
from tqdm import tqdm
import pandas as pd
import random

from data_loader_zip import Luna16DataLoader


# ------------------------------------------------------------------------------
# Vector utilities
# ------------------------------------------------------------------------------
def world_to_voxel(world_coord: np.ndarray, origin: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    return np.abs(world_coord - origin) / spacing


# ------------------------------------------------------------------------------
# Patch extraction (with SAFE boundary padding)
# ------------------------------------------------------------------------------
def extract_safe_patch(volume: np.ndarray,
                       center: np.ndarray,
                       patch_size: int = 64) -> np.ndarray:
    """
    Extract 3D patch centered at voxel coordinate (z, y, x).
    Handles boundaries safely (no ValueError, no negative padding).
    """

    half = patch_size // 2
    z, y, x = center.astype(int)

    z_start = max(z - half, 0)
    z_end = min(z + half, volume.shape[0])
    y_start = max(y - half, 0)
    y_end = min(y + half, volume.shape[1])
    x_start = max(x - half, 0)
    x_end = min(x + half, volume.shape[2])

    patch = volume[z_start:z_end, y_start:y_end, x_start:x_end]

    # Required padding to match patch_size
    pad_z1 = max(0, half - z)
    pad_z2 = max(0, (z + half) - volume.shape[0])
    pad_y1 = max(0, half - y)
    pad_y2 = max(0, (y + half) - volume.shape[1])
    pad_x1 = max(0, half - x)
    pad_x2 = max(0, (x + half) - volume.shape[2])

    patch = np.pad(
        patch,
        ((pad_z1, pad_z2), (pad_y1, pad_y2), (pad_x1, pad_x2)),
        mode="constant",
        constant_values=-1024  # background HU
    )

    return patch


# ------------------------------------------------------------------------------
# Patch dataset builder
# ------------------------------------------------------------------------------
class PatchDatasetBuilder:
    def __init__(self,
                 loader: Luna16DataLoader,
                 output_dir: str = "patches",
                 patch_size: int = 64,
                 negative_ratio: float = 1.0):
        """
        :param negative_ratio: negatives per positive nodule
        """
        self.loader = loader
        self.patch_size = patch_size
        self.output_dir = output_dir
        self.negative_ratio = negative_ratio

        os.makedirs(self.output_dir, exist_ok=True)

    # --------------------------------------------------------------------------
    def generate_negative_centers(self, volume: np.ndarray, positives: List[np.ndarray]):
        """Generates random voxel centers NOT near positive nodules."""
        negs = []
        num_neg = int(len(positives) * self.negative_ratio)

        for _ in range(num_neg):
            while True:
                z = random.randint(0, volume.shape[0]-1)
                y = random.randint(0, volume.shape[1]-1)
                x = random.randint(0, volume.shape[2]-1)

                cand = np.array([z, y, x])
                dist = min(np.linalg.norm(cand - p) for p in positives)

                if dist > self.patch_size:  # ensure far from real nodules
                    negs.append(cand)
                    break
        return negs

    # --------------------------------------------------------------------------
    def build(self):
        scans = self.loader.list_mhd_files()
        annotations = self.loader.load_annotations()

        labels = []
        idx = 0

        print(f"Found {len(scans)} scans")
        for scan_path in tqdm(scans, desc="Scans"):
            scan_name = os.path.basename(scan_path)

            # Skip if no annotation
            nods = annotations.get(scan_name, [])

            # Load volume
            volume, spacing, origin, direction = self.loader.load_mhd(scan_path)

            # Convert nodules → voxel centers
            positive_voxels = []
            for nod in nods:
                wc = nod["coord"]
                vc = world_to_voxel(wc, np.array(origin), np.array(spacing))
                vc = vc[::-1]  # SimpleITK uses Z,Y,X order → correct
                positive_voxels.append(vc)

            # Extract positive patches
            for vc in positive_voxels:
                patch = extract_safe_patch(volume, vc, self.patch_size)
                filename = f"patch_{idx:06d}_positive.npy"
                np.save(os.path.join(self.output_dir, filename), patch)
                labels.append((filename, 1, scan_name))
                idx += 1

            # Generate negative samples
            negative_voxels = self.generate_negative_centers(volume, positive_voxels)

            # Extract negative patches
            for vc in negative_voxels:
                patch = extract_safe_patch(volume, vc, self.patch_size)
                filename = f"patch_{idx:06d}_negative.npy"
                np.save(os.path.join(self.output_dir, filename), patch)
                labels.append((filename, 0, scan_name))
                idx += 1

        # Save labels CSV
        df = pd.DataFrame(labels, columns=["filename", "label", "scan"])
        csv_path = os.path.join(self.output_dir, "labels.csv")
        df.to_csv(csv_path, index=False)

        print(f"\nDONE! Saved patches to: {self.output_dir}")
        print(f"Labels CSV saved at: {csv_path}")
        return csv_path


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
def main():
    data_zip = os.path.join("..", "data", "luna16.zip")
    loader = Luna16DataLoader(data_zip)

    builder = PatchDatasetBuilder(
        loader,
        output_dir="patch_dataset",
        patch_size=64,
        negative_ratio=1.0,  # equal positives & negatives
    )

    builder.build()


if __name__ == "__main__":
    main()
