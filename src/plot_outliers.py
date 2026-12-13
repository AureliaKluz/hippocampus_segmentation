from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent
data = root / "data" / "Task04_Hippocampus"
cases = ["hippocampus_114", "hippocampus_217"]

fig, axes = plt.subplots(len(cases), 3, figsize=(10, 3.4 * len(cases)))
for row, case in enumerate(cases):
    img = nib.load(data / "imagesTr" / f"{case}.nii.gz").get_fdata()
    lbl = nib.load(data / "labelsTr" / f"{case}.nii.gz").get_fdata().astype(int)
    c = np.argwhere(lbl > 0).mean(axis=0).astype(int)
    n1, n2 = int((lbl == 1).sum()), int((lbl == 2).sum())
    views = [
        (img[c[0], :, :], lbl[c[0], :, :]),
        (img[:, c[1], :], lbl[:, c[1], :]),
        (img[:, :, c[2]], lbl[:, :, c[2]]),
    ]
    for col, (im, mk) in enumerate(views):
        ax = axes[row, col]
        ax.imshow(im.T, cmap="gray", origin="lower")
        ax.imshow(np.ma.masked_where(mk.T == 0, mk.T), cmap="autumn",
                  alpha=0.5, origin="lower", vmin=1, vmax=2)
        ax.axis("off")
    axes[row, 0].set_title(
        f"{case}\nAnterior {n1}, Posterior {n2} mm³\nstosunek {n1 / n2:.2f}".replace(".", ","),
        fontsize=9, loc="left")

plt.tight_layout()
out_file = root / "results" / "outliers_reference.png"
plt.savefig(out_file, dpi=150)
plt.close()
print("Zapisano:", out_file)