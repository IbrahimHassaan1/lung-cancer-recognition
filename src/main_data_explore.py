import sys
import os

# Ensure local imports work regardless of where main.py is executed
sys.path.append(os.path.dirname(__file__))

from data_loader_zip import Luna16DataLoader
from visualize import show_middle_slice, show_three_planes
from utils import print_volume_info


def main():
    # Path to zipped LUNA16 dataset
    zip_path = os.path.join(os.path.dirname(__file__), "..", "data", "luna16.zip")

    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"ERROR: Zip file not found at: {zip_path}")

    # Initialize loader
    loader = Luna16DataLoader(zip_path)

    # List all scans inside the ZIP
    scans = loader.list_mhd_files()
    print("Found scans:", len(scans))
    print("First 5 scans:", scans[:5])

    if len(scans) == 0:
        print("Zip archive contains no .mhd files!")
        return

    # Load first scan
    scan_name = scans[0]
    print(f"\nLoading scan: {scan_name}")

    volume, spacing, origin, direction = loader.load_mhd(scan_name)

    # Print metadata
    print_volume_info(volume, spacing)

    # Visualize middle slice
    show_middle_slice(volume)
    show_three_planes(volume)


if __name__ == "__main__":
    main()
