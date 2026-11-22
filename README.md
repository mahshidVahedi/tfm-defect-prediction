# Tabular foundation models for software defect prediction

Code for an empirical study comparing tabular foundation models (TabPFN v2, TabICL) with tree ensembles and simpler baselines for software defect prediction. The main question is how these models hold up when the test data come from a later release than the training data (cross-version prediction), compared with the usual within-project setting.

This repository is part of my MSc term project for Principles of Machine Learning at Istanbul University.

## Setup

Python 3.11 or newer.

    pip install -r requirements.txt

TabPFN and TabICL download their weights from Hugging Face on first use, and TabPFN needs a free Hugging Face token.

## Note on tooling

I used Claude (Anthropic) as a coding assistant while writing this code. All design decisions and results were checked by me.