import os
from pathlib import Path
import numpy as np
import nibabel as nib

root = Path(__file__).resolve().parent.parent
data = root / "data" / "Task04_Hippocampus"
files = sorted(f for f in (data / "labelsTr").glob("*.nii.gz")
               if not f.name.startswith("._"))
print("plików:", len(files), flush=True)

names, r = [], []
for i, f in enumerate(files, 1):
    m = np.asanyarray(nib.load(str(f)).dataobj)
    a, p = int((m == 1).sum()), int((m == 2).sum())
    names.append(f.name)
    r.append(a / p)
    if i % 20 == 0:
        print(i, flush=True)

r = np.array(r)
print("mediana:", np.median(r))
print("średnia:", r.mean())
print("5. i 95. percentyl:", np.percentile(r, [5, 95]))
for k in np.argsort(r)[-3:]:
    print(names[k], r[k])