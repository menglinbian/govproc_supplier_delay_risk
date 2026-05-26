"""Basic tests for the procurement delay-risk prototype."""

from __future__ import annotations

import pandas as pd

from src.baseline import build_baseline_model
from src.data_generator import generate_procurement_data
from src.evaluation import evaluate_binary_classifier
from src.model import build_improved_model
from src.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN, make_train_test_split


def test_data_generator_shape_and_target() -> None:
    data = generate_procurement_data(n_samples=200, random_state=7)
    assert isinstance(data, pd.DataFrame)
    assert data.shape[0] == 200
    assert TARGET_COLUMN in data.columns
    assert set(data[TARGET_COLUMN].unique()).issubset({0, 1})


def test_expected_feature_columns_exist() -> None:
    data = generate_procurement_data(n_samples=50, random_state=7)
    for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        assert column in data.columns


def test_models_train_and_evaluate() -> None:
    data = generate_procurement_data(n_samples=300, random_state=10)
    X_train, X_test, y_train, y_test = make_train_test_split(data, random_state=10)

    for model_builder in [build_baseline_model, build_improved_model]:
        model = model_builder(random_state=10)
        model.fit(X_train, y_train)
        metrics = evaluate_binary_classifier(model, X_test, y_test)
        assert "roc_auc" in metrics
        assert 0.0 <= metrics["roc_auc"] <= 1.0
        assert 0.0 <= metrics["f1"] <= 1.0
