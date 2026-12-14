"""Hyperparameter tuning with Optuna, done inside fit() on the training data only."""
import numpy as np
import optuna
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _rf(trial, seed):
    return RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 300, step=50),
        max_depth=trial.suggest_int("max_depth", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 1.0]),
        class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
        n_jobs=-1, random_state=seed)


def _xgb(trial, seed):
    from xgboost import XGBClassifier
    return XGBClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 400, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 8),
        min_child_weight=trial.suggest_float("min_child_weight", 1, 10, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        eval_metric="logloss", n_jobs=-1, random_state=seed, verbosity=0)


SPACES = {"RF": _rf, "XGB": _xgb}


class OptunaTuned(BaseEstimator, ClassifierMixin):
    """Tunes `base` by inner stratified CV (AUC) on the training data, then refits on all of it.

    Because the search runs inside fit(), the test data are never seen during tuning.
    """
    def __init__(self, base="XGB", n_trials=30, inner_folds=3, seed=0):
        self.base = base
        self.n_trials = n_trials
        self.inner_folds = inner_folds
        self.seed = seed

    def fit(self, X, y):
        build = SPACES[self.base]
        cv = StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.seed)

        def objective(trial):
            return cross_val_score(build(trial, self.seed), X, y, cv=cv, scoring="roc_auc").mean()

        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=self.seed))
        study.optimize(objective, n_trials=self.n_trials)
        self.best_params_ = study.best_params
        self.model_ = build(optuna.trial.FixedTrial(study.best_params), self.seed).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)