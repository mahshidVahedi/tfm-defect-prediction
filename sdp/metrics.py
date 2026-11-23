"""Classification and effort-aware metrics."""
import numpy as np
from sklearn.metrics import roc_auc_score, matthews_corrcoef, brier_score_loss, f1_score


def _curve_area(order, y, effort):
    e = np.concatenate([[0.0], np.cumsum(effort[order])]) / effort.sum()
    t = np.concatenate([[0.0], np.cumsum(y[order])]) / max(y.sum(), 1)
    return np.trapezoid(t, e)


def popt(y, loc, score):
    """Normalised Popt (Mende & Koschke 2010; Kamei et al. 2013).

    Modules are inspected in descending order of score/LOC (effort-aware ranking),
    ties broken by smaller LOC first. y is the defect label (0/1).
    """
    y = np.asarray(y, float)
    effort = np.maximum(np.asarray(loc, float), 1.0)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    density = y / effort
    opt = np.lexsort((effort, -density))
    worst = np.lexsort((-effort, density))
    model = np.lexsort((effort, -np.asarray(score, float) / effort))
    a_opt, a_worst, a_m = (_curve_area(o, y, effort) for o in (opt, worst, model))
    return 1 - (a_opt - a_m) / (a_opt - a_worst)


def recall_at_effort(y, loc, score, budget=0.2):
    """Share of defective modules found after inspecting `budget` of total LOC."""
    y = np.asarray(y, float)
    effort = np.maximum(np.asarray(loc, float), 1.0)
    if y.sum() == 0:
        return np.nan
    order = np.lexsort((effort, -np.asarray(score, float) / effort))
    cum = np.cumsum(effort[order]) / effort.sum()
    return y[order][cum <= budget].sum() / y.sum()


def all_metrics(y, prob, loc, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    single_class = len(np.unique(y)) < 2
    return {
        "auc": np.nan if single_class else roc_auc_score(y, prob),
        "mcc": matthews_corrcoef(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "brier": brier_score_loss(y, prob),
        "popt": popt(y, loc, prob),
        "recall20": recall_at_effort(y, loc, prob),
    }