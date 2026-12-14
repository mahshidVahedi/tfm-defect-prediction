# Tabular foundation models for software defect prediction

Code for an empirical study comparing tabular foundation models (TabPFN v2, TabICL) with tree ensembles and simpler baselines for software defect prediction. The main question is how these models hold up when the test data come from a later release than the training data (cross-version prediction), compared with the usual within-project setting.

This repository is part of my MSc term project for Principles of Machine Learning at Istanbul University.

## Setup

Python 3.12 or newer.

    pip install -r requirements.txt

TabPFN and TabICL download their weights from Hugging Face on first use, and TabPFN needs a free Hugging Face token.

## Repository layout

    data/ck/                 41 PROMISE releases (see data/README.md)
    sdp/data.py              loading releases, cross-version pairs
    sdp/metrics.py           AUC, MCC, F1, Brier, Popt, Recall@20% LOC
    sdp/models.py            LR, RF, XGB, ManualUp, TabPFN v2, TabICL
    run_experiments.py       runs the experiments, writes results/<setting>_<model>.csv
    colab_tfm.ipynb          runs TabPFN v2 and TabICL on a Colab GPU
    scripts/describe_data.py per-release statistics (release_stats.csv)
    scripts/summarize.py     mean metrics and paired Wilcoxon tests
    tests/                   unit tests for the metrics

## Settings

- Cross-version (main): train on release i, test on release i+1 of the same project. 30 pairs, 5 seeds for stochastic models.
- Within-project: 5x5 repeated stratified cross-validation on each of the 41 releases.

Popt and Recall@20% rank classes by predicted probability divided by LOC. ManualUp (smallest classes first) is the unsupervised reference for these two metrics.

## Reproducing the results

    python -m pytest tests
    python run_experiments.py --models LR ManualUp RF XGB --settings cv wp
    python scripts/summarize.py

Existing files in results/ are skipped. Delete a file to rerun that model.

## Note on tooling

I used Claude (Anthropic) as a coding assistant while writing this code. All design decisions and results were checked by me.