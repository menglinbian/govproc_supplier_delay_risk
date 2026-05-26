"""Preprocessing utilities for procurement delay-risk modeling."""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "delay_risk"

NUMERIC_FEATURES: List[str] = [
    "contract_amount",
    "planned_delivery_days",
    "number_of_bids",
    "supplier_past_delay_rate",
    "supplier_contract_count",
    "market_competition_index",
    "prior_dispute_count",
    "contract_complexity_score",
    "award_to_start_days",
]

CATEGORICAL_FEATURES: List[str] = [
    "procurement_method",
    "category",
    "supplier_size",
    "region",
]


def split_features_target(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into feature matrix X and target vector y."""
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in input data.")
    return data.drop(columns=[TARGET_COLUMN]), data[TARGET_COLUMN]


def build_preprocessor() -> ColumnTransformer:
    """Build a preprocessing transformer for numeric and categorical columns."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def make_train_test_split(
    data: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
):
    """Create a stratified train-test split."""
    X, y = split_features_target(data)
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
