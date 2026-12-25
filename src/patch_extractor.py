import os
import numpy as np
import sys
from tqdm import tqdm

sys.path.append(os.path.dirname(__file__))

from data_loader_zip import Luna16DataLoader
from utils import normalize_hu

class PatchExtractor:
    def __init__(self, loader: Luna16DataLoader, patch_size=32, output_dir="../data/patches"):
        self.loader = loader
        self.patch_size = patch_size
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    @staticmethod
    def world_to_voxel(coord, origin, spacing):
        """Convert world (mm) to voxel coordinates"""
        return np.round((coord - origin) / spacing).astype(int)

    def extract_patch(self, volume, center, size):
        """Extract cubic patch around center"""
        z, y, x = center
        half = size // 2
        z1, z2 = max(0, z - half), min(volume.shape[0], z + half)
        y1, y2 = max(0, y - half), min(volume.shape[1], y + half)
        x1, x2 = max(0, x - half), min(volume.shape[2], x + half)
        patch = volume[z1:z2, y1:y2, x1:x2]
        # Pad if patch is smaller than size
        pad_width = [(0, size - patch.shape[0]),
                     (0, size - patch.shape[1]),
                     (0, size - patch.shape[2])]
        patch = np.pad(patch, pad_width, mode='constant', constant_values=0)
        return patch

    def run(self):
        scans = self.loader.list_mhd_files()
        annotations = self.loader.load_annotations()  # should return list of dicts per scan
        print(f"Found {len(scans)} scans, extracting patches...")

        for scan_name in tqdm(scans):
            volume, spacing, origin, _ = self.loader.load_mhd(scan_name)
            volume = normalize_hu(volume)

            # Get nodules for this scan
            nodules = annotations.get(scan_name, [])
            for i, nodule in enumerate(nodules):
                voxel_center = self.world_to_voxel(nodule['coord'], origin, spacing)
                patch = self.extract_patch(volume, voxel_center, self.patch_size)

                # Save patch
                patch_name = f"{os.path.basename(scan_name).replace('.mhd','')}_nodule{i}.npy"
                np.save(os.path.join(self.output_dir, patch_name), patch)


if __name__ == "__main__":
    zip_path = os.path.join(os.path.dirname(__file__), "..", "data", "luna16.zip")
    loader = Luna16DataLoader(zip_path)
    extractor = PatchExtractor(loader, patch_size=32)
    extractor.run()
