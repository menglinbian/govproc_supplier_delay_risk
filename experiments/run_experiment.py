"""Run the full procurement supplier delay-risk experiment.

This script can be executed from the repository root:

    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.baseline import build_baseline_model
from src.data_generator import generate_procurement_data
from src.evaluation import evaluate_binary_classifier
from src.model import build_improved_model
from src.preprocessing import make_train_test_split
from src.visualization import plot_model_comparison


def main() -> None:
    """Run data generation, modeling, evaluation, and output export."""
    output_dir = ROOT_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)

    print("Generating synthetic procurement data...")
    data = generate_procurement_data(n_samples=3000, random_state=42)
    data.to_csv(output_dir / "synthetic_procurement_data.csv", index=False)

    X_train, X_test, y_train, y_test = make_train_test_split(
        data,
        test_size=0.25,
        random_state=42,
    )

    models = {
        "baseline_logistic_regression": build_baseline_model(random_state=42),
        "improved_random_forest": build_improved_model(random_state=42),
    }

    results = []
    prediction_samples = X_test.copy().reset_index(drop=True).head(20)
    prediction_samples["actual_delay_risk"] = y_test.reset_index(drop=True).head(20)

    for model_name, model in models.items():
        print(f"Training {model_name}...")
        model.fit(X_train, y_train)
        metrics = evaluate_binary_classifier(model, X_test, y_test)
        metrics["model"] = model_name
        results.append(metrics)

        prediction_samples[f"{model_name}_risk_score"] = model.predict_proba(
            prediction_samples.drop(
                columns=[col for col in prediction_samples.columns if col.endswith("risk_score") or col == "actual_delay_risk"],
                errors="ignore",
            )
        )[:, 1].round(4)

    metrics_df = pd.DataFrame(results)[
        ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    ]
    metrics_path = output_dir / "metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    predictions_path = output_dir / "predictions_sample.csv"
    prediction_samples.to_csv(predictions_path, index=False)

    chart_path = plot_model_comparison(metrics_df, output_dir / "model_comparison.png")

    print(f"Evaluation metrics saved to {metrics_path}")
    print(f"Prediction sample saved to {predictions_path}")
    print(f"Comparison chart saved to {chart_path}")
    print("\nMetrics:")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
