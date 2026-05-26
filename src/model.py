"""Improved model for procurement supplier delay-risk prediction."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_improved_model(random_state: int = 42) -> Pipeline:
    """Build a lightweight improved model using random forests.

    Random forests can capture non-linear interactions among procurement method,
    contract complexity, supplier history, and market competition while still
    remaining easy to run on a laptop.
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=180,
                    max_depth=8,
                    min_samples_leaf=8,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
