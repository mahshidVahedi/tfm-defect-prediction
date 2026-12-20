from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

RES = Path(__file__).resolve().parent.parent / "results"
OUT = RES / "stats"
OUT.mkdir(exist_ok=True)

MODELS = ["LR", "RF-tuned", "XGB-tuned", "TabPFNv2", "TabICL", "ManualUp"]
METRICS = {"auc": True, "mcc": True, "brier": False, "popt": True, "recall20": True}  # True = higher is better
EFFORT_ONLY = {"popt", "recall20"}  # the only metrics where ManualUp is meaningful
EXTREME = {"xalan-2.7", "log4j-1.2"}  # releases with >90% defective classes (same as sdp.data)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def load(setting):
    files = [RES / f"{setting}_{m}.csv" for m in MODELS if (RES / f"{setting}_{m}.csv").exists()]
    df = pd.concat(pd.read_csv(f) for f in files)
    if setting == "wp":  # compare on the folds every model has
        n = df["model"].nunique()
        df = df[df.groupby(["release", "fold"])["model"].transform("nunique") == n]
    return df


def per_unit(df, setting, metric):
    key = "release" if setting == "wp" else "test"
    return df.groupby([key, "model"])[metric].mean().unstack("model")


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def magnitude(d):
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def analyse(df, setting, label=""):
    rank_rows, pair_rows = [], []
    for metric, higher in METRICS.items():
        wide = per_unit(df, setting, metric)
        cols = [m for m in MODELS if m in wide.columns and (m != "ManualUp" or metric in EFFORT_ONLY)]
        wide = wide[cols].dropna()
        k, n = len(cols), len(wide)
        ranks = wide.rank(axis=1, ascending=not higher).mean()
        stat, p = friedmanchisquare(*[wide[c] for c in cols])
        cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * n))
        for m in cols:
            rank_rows.append({"metric": metric, "model": m, "mean": wide[m].mean(),
                              "mean_rank": ranks[m], "friedman_p": p, "nemenyi_cd": cd, "n": n})
        pairs = list(itertools.combinations(cols, 2))
        raw = [wilcoxon(wide[a], wide[b]).pvalue for a, b in pairs]
        for (a, b), pr, pa in zip(pairs, raw, holm(raw)):
            d = cliffs_delta(wide[a], wide[b])
            pair_rows.append({"metric": metric, "a": a, "b": b, "mean_a": wide[a].mean(),
                              "mean_b": wide[b].mean(), "p_raw": pr, "p_holm": pa,
                              "cliffs_delta": d, "magnitude": magnitude(d)})
    ranks, pairs = pd.DataFrame(rank_rows), pd.DataFrame(pair_rows)
    ranks.to_csv(OUT / f"{setting}{label}_ranks.csv", index=False)
    pairs.to_csv(OUT / f"{setting}{label}_pairs.csv", index=False)
    return ranks, pairs


def auc_drop(wp, cv):
    """WP AUC minus CV AUC, on the 30 releases that are test releases in the CV setting."""
    w = per_unit(wp, "wp", "auc")
    c = per_unit(cv, "cv", "auc")
    cols = [m for m in MODELS if m != "ManualUp" and m in w.columns and m in c.columns]
    drop = (w.loc[c.index, cols] - c[cols])
    rows = [{"model": m, "wp_auc": w.loc[c.index, m].mean(), "cv_auc": c[m].mean(),
             "drop": drop[m].mean()} for m in cols]
    table = pd.DataFrame(rows)
    pairs = list(itertools.combinations(cols, 2))
    raw = [wilcoxon(drop[a], drop[b]).pvalue for a, b in pairs]
    tests = pd.DataFrame([{"a": a, "b": b, "drop_a": drop[a].mean(), "drop_b": drop[b].mean(),
                           "p_raw": pr, "p_holm": pa, "cliffs_delta": cliffs_delta(drop[a], drop[b])}
                          for (a, b), pr, pa in zip(pairs, raw, holm(raw))])
    table.to_csv(OUT / "auc_drop.csv", index=False)
    tests.to_csv(OUT / "auc_drop_tests.csv", index=False)
    return table, tests


def show_ranks(r):
    print(r.pivot(index="model", columns="metric", values="mean_rank").round(2).to_string())
    print("  Friedman p:", r.groupby("metric")["friedman_p"].first().map("{:.2g}".format).to_dict())
    print("  Nemenyi CD:", r.groupby("metric")["nemenyi_cd"].first().round(2).to_dict())


def show_pairs(p, metrics=("auc", "popt")):
    sig = p[p["metric"].isin(metrics)].copy()
    sig["sig"] = np.where(sig["p_holm"] < 0.05, "*", "")
    print(sig[["metric", "a", "b", "mean_a", "mean_b", "p_holm", "cliffs_delta", "magnitude", "sig"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    cv, wp = load("cv"), load("wp")
    for name, df, setting in [("CROSS-VERSION", cv, "cv"), ("WITHIN-PROJECT", wp, "wp")]:
        r, p = analyse(df, setting)
        print(f"\n===== {name}: mean ranks (1 = best)")
        show_ranks(r)
        print(f"\n----- {name}: pairwise Wilcoxon, Holm-corrected (* = p_holm < 0.05)")
        show_pairs(p)

    if (RES / "cp_LR.csv").exists():
        r, p = analyse(load("cp"), "cp")
        print("\n===== CROSS-PROJECT: mean ranks (1 = best)")
        show_ranks(r)
        print("\n----- CROSS-PROJECT: pairwise Wilcoxon, Holm-corrected")
        show_pairs(p)

    t, tests = auc_drop(wp, cv)
    print("\n===== AUC drop from WP to CV on the same 30 test releases")
    print(t.round(3).to_string(index=False))
    print(tests.round(3).to_string(index=False))

    keep = ~cv["test"].isin(EXTREME)
    r, p = analyse(cv[keep], "cv", "_no_extreme")
    print(f"\n===== SENSITIVITY: cross-version without {sorted(EXTREME)} ({cv[keep]['test'].nunique()} pairs)")
    show_ranks(r)
    show_pairs(p)