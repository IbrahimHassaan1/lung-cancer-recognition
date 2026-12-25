import sys
import os
import numpy as np
import plotly.graph_objects as go
from skimage import measure

sys.path.append(os.path.dirname(__file__))

from data_loader_zip import Luna16DataLoader  # should support both CT and mask loading
from utils import normalize_hu


def render_3d_with_mask(volume: np.ndarray, mask: np.ndarray = None, level: float = None):
    """
    Render 3D CT volume with optional mask overlay
    Args:
        volume: normalized CT volume (0-1)
        mask: binary mask of lungs/nodules (same shape as volume)
        level: isosurface threshold for CT volume
    """
    vmin, vmax = volume.min(), volume.max()
    print(f"CT Volume min/max: {vmin:.4f}/{vmax:.4f}")

    if vmax == 0:
        print("Volume is empty, cannot render 3D surface.")
        return

    # Auto-level if not provided
    if level is None:
        level = (vmin + vmax) / 2
    level = np.clip(level, vmin, vmax)
    print(f"CT marching cubes level: {level:.4f}")

    # --- CT volume mesh ---
    verts, faces, normals, values = measure.marching_cubes(volume, level=level)
    ct_mesh = go.Mesh3d(
        x=verts[:, 0],
        y=verts[:, 1],
        z=verts[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        color='lightgray',
        opacity=0.3,
        name='CT'
    )

    data = [ct_mesh]

    # --- Optional mask overlay ---
    if mask is not None and mask.max() > 0:
        print("Rendering mask overlay...")
        # Use marching cubes for mask
        mask_verts, mask_faces, _, _ = measure.marching_cubes(mask, level=0.5)
        mask_mesh = go.Mesh3d(
            x=mask_verts[:, 0],
            y=mask_verts[:, 1],
            z=mask_verts[:, 2],
            i=mask_faces[:, 0],
            j=mask_faces[:, 1],
            k=mask_faces[:, 2],
            color='red',
            opacity=0.5,
            name='Mask'
        )
        data.append(mask_mesh)

    # --- Render ---
    fig = go.Figure(data)
    fig.update_layout(scene=dict(
        xaxis_title='Z', yaxis_title='Y', zaxis_title='X',
        aspectmode='data'
    ))
    fig.show()


def main():
    zip_path = os.path.join(os.path.dirname(__file__), "..", "data", "luna16.zip")
    loader = Luna16DataLoader(zip_path)

    # Load first CT scan
    scans = loader.list_mhd_files()
    if len(scans) == 0:
        print("No CT scans found")
        return

    scan_name = scans[0]
    print(f"Loading scan: {scan_name}")
    volume, spacing, origin, direction = loader.load_mhd(scan_name)
    volume_norm = normalize_hu(volume)
    volume_down = volume_norm[::2, ::2, ::2]

    # Load corresponding lung mask if available
    mask_scans = loader.list_mhd_files()  # Implement this in your loader
    mask_down = None
    if mask_scans:
        mask_name = mask_scans[0]
        print(f"Loading mask: {mask_name}")
        mask, _, _, _ = loader.load_mhd(mask_name)
        mask_down = mask[::2, ::2, ::2]

    print(f"Rendering 3D volume of shape {volume_down.shape}")
    render_3d_with_mask(volume_down, mask=mask_down)


if __name__ == "__main__":
    main()
