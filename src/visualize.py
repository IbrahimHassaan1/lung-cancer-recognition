import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("TkAgg")    # or "Qt5Agg"


def show_middle_slice(volume):
    """Show middle axial slice."""
    z = volume.shape[0] // 2
    plt.imshow(volume[z], cmap='gray')
    plt.title(f"Middle Slice (z={z})")
    plt.axis('off')
    plt.show()


def show_three_planes(volume):
    """Show axial, coronal, sagittal planes."""
    z = volume.shape[0] // 2
    y = volume.shape[1] // 2
    x = volume.shape[2] // 2

    fig, ax = plt.subplots(1, 3, figsize=(12, 4))

    ax[0].imshow(volume[z], cmap='gray')
    ax[0].set_title("Axial")
    ax[0].axis('off')

    ax[1].imshow(volume[:, y, :], cmap='gray')
    ax[1].set_title("Coronal")
    ax[1].axis('off')

    ax[2].imshow(volume[:, :, x], cmap='gray')
    ax[2].set_title("Sagittal")
    ax[2].axis('off')

    plt.show()
