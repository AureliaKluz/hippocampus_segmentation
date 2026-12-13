import glob
import pandas as pd

for path in sorted(glob.glob("results/runs/*/eval_*.csv")):
    df = pd.read_csv(path)
    n = int(df.isna().sum().sum())
    print(path, "-> liczba NaN:", n)