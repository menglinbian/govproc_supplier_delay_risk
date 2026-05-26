"""Visualization utilities for experiment results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_model_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Create a bar chart comparing models on selected evaluation metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    selected = metrics_df.set_index("model")[["f1", "roc_auc", "average_precision"]]
    ax = selected.plot(kind="bar", figsize=(8, 5))
    ax.set_title("Procurement Delay-Risk Model Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(title="Metric")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path
