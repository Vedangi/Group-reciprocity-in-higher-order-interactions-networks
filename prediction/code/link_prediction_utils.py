""" Utilities for prediction experiments

"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


# ---------------------------------------------------------------------------
# Horizon labels and temporal partitions

def add_labels(delay_frame, horizon, t_end):
    """Derive the three labels and remove right-censored focal rows."""
    frame = delay_frame[
        delay_frame["t"].to_numpy() <= t_end - horizon
    ].copy()
    dyad = (frame["d_dyad"].to_numpy() <= horizon).astype(np.int8)
    overlap = (frame["d_overlap"].to_numpy() <= horizon).astype(np.int8)
    exact = (frame["d_exact"].to_numpy() <= horizon).astype(np.int8)

    frame["y_dyad"] = dyad
    frame["y_group_overlap"] = overlap
    frame["y_group_exact"] = exact
    # A strict overlap response necessarily includes s, hence is also dyadic.
    frame["y_mode"] = np.where(dyad == 1, overlap, -1).astype(np.int8)
    return frame.reset_index(drop=True)


def temporal_cutoffs(times, train_q=0.50, val_q=0.75):
    """Choose fixed train/validation cut times from the causal sample stream."""
    if not 0 < train_q < val_q < 1:
        raise ValueError("Require 0 < train_q < val_q < 1")
    train_cut, val_cut = np.quantile(times, [train_q, val_q])
    return float(train_cut), float(val_cut)


def temporal_masks(frame, horizon, train_cut, val_cut):
    """Return embargoed train, validation, and test masks."""
    times = frame["t"].to_numpy()
    train = (times + horizon) <= train_cut
    valid = (times >= train_cut) & ((times + horizon) <= val_cut)
    test = times >= val_cut
    return train, valid, test


def label_population(frame, label, train, valid, test):
    """Apply the population restriction associated with one label."""
    if label == "y_mode":
        eligible = frame[label].to_numpy() >= 0
    elif label == "y_group_exact":
        eligible = frame["k"].to_numpy() >= 3
    else:
        eligible = np.ones(len(frame), dtype=bool)
    return train & eligible, valid & eligible, test & eligible


# ---------------------------------------------------------------------------
# Models and scores

def make_logreg():
    return (
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=1.0,
        ),
        True,
    )


def make_lgbm(pruning=False):
    import lightgbm as lgb

    return (
        lgb.LGBMClassifier(
            n_estimators=100 if pruning else 300,
            learning_rate=0.06 if pruning else 0.04,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.85,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=7,
            n_jobs=-1,
            verbosity=-1,
        ),
        False,
    )

