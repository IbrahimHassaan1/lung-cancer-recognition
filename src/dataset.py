# dataset.py
import os
import csv
import numpy as np
import random
import torch
from torch.utils.data import Dataset

class PatchNpyDataset(Dataset):
    """
    Loads patches saved as .npy and labels from labels.csv
    labels.csv expected columns: filename,label,scan  (labels in {0,1})
    Returns: (tensor float32 shape (1,D,H,W), label tensor long or float)
    """

    def __init__(self, root_dir, labels_csv, transform=None, preload=False):
        """
        root_dir: root folder that contains patch files + labels.csv
        labels_csv: path to csv
        transform: function(arr) -> arr (numpy) for augmentation
        preload: if True, load all arrays into RAM (memory permitting)
        """
        self.root = root_dir
        self.transform = transform
        self.entries = []

        with open(labels_csv, newline="") as f:
            rdr = csv.DictReader(f)
            for r in rdr:
                rel = r["filename"]
                label = int(r["label"])
                full = os.path.join(self.root, rel)
                if os.path.exists(full):
                    self.entries.append((full, label))
        if len(self.entries) == 0:
            raise RuntimeError(f"No patches found in {self.root} using {labels_csv}")

        self.preload = preload
        if preload:
            self.cache = [np.load(fn).astype(np.float32) for fn, _ in self.entries]
        else:
            self.cache = None

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        if self.preload:
            arr = self.cache[idx]
        else:
            fn, label = self.entries[idx]
            arr = np.load(fn).astype(np.float32)

        # arr shape expected (D,H,W) -> convert to (1,D,H,W)
        if arr.ndim == 3:
            arr = np.expand_dims(arr, 0)
        # optional transform (numpy)
        if self.transform is not None:
            arr = self.transform(arr)

        # to tensor
        tensor = torch.tensor(arr, dtype=torch.float32)
        label = self.entries[idx][1]
        # return label as float for BCEWithLogitsLoss
        return tensor, torch.tensor(label, dtype=torch.float32)
