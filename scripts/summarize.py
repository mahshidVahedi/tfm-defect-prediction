from pathlib import Path
import itertools
import pandas as pd
from scipy.stats import wilcoxon

RES = Path(__file__).resolve().parent.parent / "results"
METRICS = ["auc", "mcc", "brier", "popt", "recall20"]

for setting, key in [("cv", "test"), ("wp", "release")]:
    files = sorted(RES.glob(f"{setting}_*.csv"))
    if not files:
        continue
    df = pd.concat(pd.read_csv(f) for f in files)
    if setting == "wp":
    # tuned models were run on fewer folds; compare all models on the folds they share
        n_models = df["model"].nunique()
        shared = df.groupby(["release", "fold"])["model"].transform("nunique") == n_models
        df = df[shared]
        print(f"\n(wp: using {df['fold'].nunique()} folds per release shared by all models)")
    # average seeds/folds first, so every pair or release counts once
    per_unit = df.groupby(["model", key])[METRICS].mean()
    print(f"\n== {setting}: mean over {per_unit.reset_index()[key].nunique()} {'pairs' if setting == 'cv' else 'releases'}")
    print(per_unit.groupby("model").mean().round(3).to_string())

    for metric in ["popt", "auc"]:
        wide = per_unit[metric].unstack("model")
        models = [m for m in wide.columns if not (metric == "auc" and m == "ManualUp")]
        print(f"\n  paired Wilcoxon on {metric} (row model wins / total, p-value)")
        for a, b in itertools.combinations(models, 2):
            pair = wide[[a, b]].dropna()
            p = wilcoxon(pair[a], pair[b]).pvalue
            print(f"  {a:>8} vs {b:<8} {int((pair[a] > pair[b]).sum()):>2}/{len(pair)}  p={p:.4f}")