import sys
import os
import numpy as np
import plotly.graph_objects as go
from skimage import measure

sys.path.append(os.path.dirname(__file__))

from data_loader_zip import Luna16DataLoader
from utils import normalize_hu


def render_3d(volume: np.ndarray, level: float = None):
    """
    Render 3D CT volume using marching cubes
    """
    vmin, vmax = volume.min(), volume.max()
    print(f"Volume min/max: {vmin:.4f}/{vmax:.4f}")

    if vmax == 0:
        print("Volume is empty, cannot render 3D surface.")
        return

    # If level is not specified, set to middle of the range
    if level is None:
        level = (vmin + vmax) / 2

    # Clip level to valid range
    level = np.clip(level, vmin, vmax)
    print(f"Using marching cubes level: {level:.4f}")

    print("Running marching cubes...")
    verts, faces, normals, values = measure.marching_cubes(volume, level=level)

    print(f"Vertices: {verts.shape}, Faces: {faces.shape}")

    # Create 3D mesh
    mesh = go.Mesh3d(
        x=verts[:, 0],
        y=verts[:, 1],
        z=verts[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        color='lightblue',
        opacity=0.5,
    )

    fig = go.Figure(mesh)
    fig.update_layout(scene=dict(
        xaxis_title='Z', yaxis_title='Y', zaxis_title='X',
        aspectmode='data'
    ))
    fig.show()


def main():
    zip_path = os.path.join(os.path.dirname(__file__), "..", "data", "luna16.zip")
    loader = Luna16DataLoader(zip_path)

    scans = loader.list_mhd_files()
    if len(scans) == 0:
        print("No scans found in ZIP")
        return

    scan_name = scans[0]
    print(f"Loading scan: {scan_name}")

    volume, spacing, origin, direction = loader.load_mhd(scan_name)

    # Normalize HU for lungs
    volume_norm = normalize_hu(volume)

    # Optional: downsample for faster 3D rendering
    volume_down = volume_norm[::2, ::2, ::2]

    print(f"Rendering 3D volume of shape {volume_down.shape}")
    render_3d(volume_down)  # level auto-set


if __name__ == "__main__":
    main()
