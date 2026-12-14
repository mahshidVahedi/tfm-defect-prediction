"""Model factory. Preprocessing lives inside each model, so it is fit on training data only."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

log1p = FunctionTransformer(np.log1p, validate=False)


class ManualUp(BaseEstimator, ClassifierMixin):
    """Unsupervised effort-aware baseline (Zhou et al. 2018): smaller classes first.

    Score = 1/(LOC+1), so ranking by score/LOC puts the smallest classes first.
    Only meaningful for effort-aware metrics, not for AUC/MCC.
    """
    def __init__(self, loc_index):
        self.loc_index = loc_index

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        s = 1.0 / (X[:, self.loc_index] + 1.0)
        s = s / s.max()
        return np.column_stack([1 - s, s])


def make_model(name, seed=0, loc_index=10):
    if name == "LR":
        return make_pipeline(log1p, StandardScaler(),
                             LogisticRegression(max_iter=2000, C=1.0))
    if name == "RF":
        return RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed)
    if name == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                             subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                             n_jobs=-1, random_state=seed, verbosity=0)
    if name in ("RF-tuned", "XGB-tuned"):
        from sdp.tuning import OptunaTuned
        return OptunaTuned(base=name.split("-")[0], n_trials=30, inner_folds=3, seed=seed)
    if name == "ManualUp":
        return ManualUp(loc_index)
    if name == "TabPFNv2":
        # Use the original v2 checkpoint from the Nature paper, pretrained on
        # synthetic data only. The package's default v2 checkpoint is a
        # "finetuned" variant, so we pin the file explicitly.
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        from tabpfn.model_loading import prepend_cache_path
        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V2,
            model_path=prepend_cache_path("tabpfn-v2-classifier.ckpt"),
            random_state=seed,
        )
    if name == "TabICL":
        from tabicl import TabICLClassifier
        return TabICLClassifier(random_state=seed)
    raise ValueError(name)