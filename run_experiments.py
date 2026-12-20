import argparse, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from sdp.data import load_release, cross_version_pairs, cross_project_splits, all_releases, xy, FEATURES
from sdp.metrics import all_metrics
from sdp.models import make_model

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
LOC_IDX = FEATURES.index("loc")
DETERMINISTIC = {"LR", "ManualUp"}


def fit_predict(name, seed, Xtr, ytr, Xte):
    m = make_model(name, seed=seed, loc_index=LOC_IDX)
    t0 = time.time()
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    return p, time.time() - t0


def run_cv(name, seeds):
    rows = []
    for train, test in cross_version_pairs():
        Xtr, ytr, _, _ = xy(load_release(train))
        Xte, yte, loc, _ = xy(load_release(test))
        for s in ([0] if name in DETERMINISTIC else seeds):
            p, sec = fit_predict(name, s, Xtr, ytr, Xte)
            rows.append({"train": train, "test": test, "seed": s, "model": name,
                         "sec": sec, **all_metrics(yte, p, loc)})
        print(f"  cv {name} {train}->{test} auc={rows[-1]['auc']:.3f} popt={rows[-1]['popt']:.3f}", flush=True)
    return pd.DataFrame(rows)


def run_cp(name, seeds):
    rows = []
    for target, sources in cross_project_splits():
        parts = [xy(load_release(r)) for r in sources]
        Xtr = np.vstack([p[0] for p in parts])
        ytr = np.concatenate([p[1] for p in parts])
        Xte, yte, loc, _ = xy(load_release(target))
        for s in ([0] if name in DETERMINISTIC else seeds):
            p, sec = fit_predict(name, s, Xtr, ytr, Xte)
            rows.append({"test": target, "n_train": len(ytr), "seed": s, "model": name,
                         "sec": sec, **all_metrics(yte, p, loc)})
        print(f"  cp {name} ->{target} auc={rows[-1]['auc']:.3f} popt={rows[-1]['popt']:.3f}", flush=True)
    return pd.DataFrame(rows)


def run_wp(name, repeats, folds=5):
    rows = []
    for rel in all_releases():
        X, y, loc, _ = xy(load_release(rel))
        if min(y.sum(), len(y) - y.sum()) < folds:
            continue  # too few minority-class modules for stratified folds
        rskf = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=42)
        for i, (tr, te) in enumerate(rskf.split(X, y)):
            p, sec = fit_predict(name, i // folds, X[tr], y[tr], X[te])
            rows.append({"release": rel, "fold": i, "model": name, "sec": sec,
                         **all_metrics(y[te], p, loc[te])})
        print(f"  wp {name} {rel} done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["LR", "RF", "XGB", "ManualUp"])
    ap.add_argument("--settings", nargs="+", default=["cv", "wp"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--wp_repeats", type=int, default=5)
    a = ap.parse_args()
    for setting in a.settings:
        for name in a.models:
            f = OUT / f"{setting}_{name}.csv"
            if f.exists():
                print(f"skip {f.name}")
                continue
            print(f"== {setting} {name}")
            if setting == "cv":
                df = run_cv(name, list(range(a.seeds)))
            elif setting == "cp":
                df = run_cp(name, list(range(a.seeds)))
            else:
                df = run_wp(name, a.wp_repeats)
            df.to_csv(f, index=False)