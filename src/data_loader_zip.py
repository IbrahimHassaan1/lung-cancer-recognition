import os
import zipfile
import tempfile
import SimpleITK as sitk
import numpy as np
from typing import Tuple, Optional, List
import pandas as pd

class Luna16DataLoader:
    """
    Full LUNA16 loader supporting:
    - .mhd + .raw
    - .mhd + .zraw
    - .mha
    - ZIP archives
    - Extract-on-demand loading into temp directory
    """

    def __init__(self, data_path: str):
        self.data_path = data_path
        self.is_zip = data_path.lower().endswith(".zip")

        if self.is_zip:
            self.z = zipfile.ZipFile(data_path, "r")
        else:
            self.z = None

    # -------------------------------------------------------------
    # List files
    # -------------------------------------------------------------
    def list_mhd_files(self) -> List[str]:
        """Return a list of all .mhd files inside ZIP or folder."""
        if self.is_zip:
            return [f for f in self.z.namelist() if f.lower().endswith(".mhd")]
        else:
            mhd_files = []
            for root, _, files in os.walk(self.data_path):
                for f in files:
                    if f.lower().endswith(".mhd"):
                        mhd_files.append(os.path.join(root, f))
            return mhd_files

    # -------------------------------------------------------------
    # Support reading .mhd header
    # -------------------------------------------------------------
    @staticmethod
    def parse_mhd_header(mhd_path: str) -> str:
        """Extract ElementDataFile from an .mhd header."""
        with open(mhd_path, "r") as f:
            for line in f:
                if "ElementDataFile" in line:
                    return line.split("=")[1].strip()
        raise ValueError(f"ElementDataFile not found in {mhd_path}")

    # -------------------------------------------------------------
    # Load Volume
    # -------------------------------------------------------------
    def load_mhd(self, mhd_path: str) -> Tuple[np.ndarray, tuple, tuple, tuple]:
        """
        Load a volume given either a ZIP-based path or a real path.
        Returns:
            volume (numpy array)
            spacing (tuple)
            origin (tuple)
            direction (tuple)
        """

        # Case 1: ZIP archive
        if self.is_zip:
            tmp_dir = tempfile.mkdtemp()

            # Extract MHD
            mhd_name = os.path.basename(mhd_path)
            mhd_tmp_path = os.path.join(tmp_dir, mhd_name)

            with open(mhd_tmp_path, "wb") as f:
                f.write(self.z.read(mhd_path))

            # Parse RAW/ZRAW filename
            raw_filename = self.parse_mhd_header(mhd_tmp_path)

            # Build ZIP path
            raw_zip_path = os.path.join(os.path.dirname(mhd_path), raw_filename).replace("\\", "/")

            if raw_zip_path not in self.z.namelist():
                raise FileNotFoundError(f"RAW file missing in ZIP: {raw_zip_path}")

            # Extract RAW/ZRAW file
            raw_tmp_path = os.path.join(tmp_dir, raw_filename)
            with open(raw_tmp_path, "wb") as f:
                f.write(self.z.read(raw_zip_path))

            # Load with SimpleITK
            img = sitk.ReadImage(mhd_tmp_path)
            vol = sitk.GetArrayFromImage(img)

            return (
                vol.astype(np.int16),
                img.GetSpacing(),
                img.GetOrigin(),
                img.GetDirection(),
            )

        # Case 2: Unzipped folder
        else:
            img = sitk.ReadImage(mhd_path)
            vol = sitk.GetArrayFromImage(img)

            return (
                vol.astype(np.int16),
                img.GetSpacing(),
                img.GetOrigin(),
                img.GetDirection(),
            )
    def load_annotations(self, csv_name="annotations.csv"):
        """
        Load LUNA16 annotations from CSV.
        Returns:
            dict: {scan_name (mhd file): list of {'coord': np.array([x_mm, y_mm, z_mm]), 'diameter_mm': float}}
        """
        annotations = {}
        if self.is_zip:
            if csv_name not in self.z.namelist():
                raise FileNotFoundError(f"{csv_name} not found in ZIP")

            with self.z.open(csv_name) as f:
                df = pd.read_csv(f)
        else:
            csv_path = os.path.join(self.data_path, csv_name)
            df = pd.read_csv(csv_path)

        # Group annotations by scan
        for scan_id, group in df.groupby("seriesuid"):
            nodule_list = []
            for _, row in group.iterrows():
                coord = np.array([row["coordX"], row["coordY"], row["coordZ"]])
                diameter = row["diameter_mm"]
                nodule_list.append({"coord": coord, "diameter_mm": diameter})
            # Convert seriesuid to mhd filename
            scan_name = f"{scan_id}.mhd"
            annotations[scan_name] = nodule_list

        return annotations