import os, glob
import numpy as np
import nibabel as nib

folder = r"C:\Users\aurel\PycharmProjects\hippocampus-segmentation\data\Task04_Hippocampus\labelsTr"
files = sorted(f for f in glob.glob(os.path.join(folder, "*.nii.gz"))
               if not os.path.basename(f).startswith("._"))
print("plików:", len(files), flush=True)

names, r = [], []
for i, f in enumerate(files, 1):
    m = np.asanyarray(nib.load(f).dataobj)
    a, p = int((m == 1).sum()), int((m == 2).sum())
    names.append(os.path.basename(f))
    r.append(a / p)
    if i % 20 == 0:
        print(i, flush=True)

r = np.array(r)
print("mediana:", np.median(r))
print("średnia:", r.mean())
print("5. i 95. percentyl:", np.percentile(r, [5, 95]))
for k in np.argsort(r)[-3:]:
    print(names[k], r[k])