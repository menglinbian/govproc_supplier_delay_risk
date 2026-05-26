"""Synthetic data generator for government procurement delivery-delay risk.

The generated data is not intended to represent any specific agency, supplier,
or country. It creates plausible relationships for a reproducible research
prototype in digital government, public procurement, and supply-chain analytics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


PROCUREMENT_METHODS = ["open_tender", "restricted_tender", "framework", "emergency"]
CATEGORIES = ["medical", "it_equipment", "office", "construction", "logistics"]
SUPPLIER_SIZE = ["small", "medium", "large"]
REGIONS = ["north", "south", "east", "west", "central"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Convert linear scores into probabilities."""
    return 1 / (1 + np.exp(-x))


def generate_procurement_data(n_samples: int = 3000, random_state: int = 42) -> pd.DataFrame:
    """Generate synthetic public procurement contract records.

    Parameters
    ----------
    n_samples:
        Number of procurement records to generate.
    random_state:
        Seed for reproducible results.

    Returns
    -------
    pandas.DataFrame
        A synthetic dataset with feature columns and a binary target named
        ``delay_risk``.
    """
    rng = np.random.default_rng(random_state)

    contract_amount = rng.lognormal(mean=10.2, sigma=0.75, size=n_samples)
    planned_delivery_days = rng.integers(10, 180, size=n_samples)
    number_of_bids = rng.poisson(lam=4, size=n_samples) + 1
    supplier_past_delay_rate = np.clip(rng.beta(a=2.0, b=6.0, size=n_samples), 0, 1)
    supplier_contract_count = rng.poisson(lam=12, size=n_samples)
    market_competition_index = np.clip(rng.normal(loc=0.55, scale=0.18, size=n_samples), 0, 1)
    prior_dispute_count = rng.poisson(lam=0.4, size=n_samples)
    contract_complexity_score = np.clip(rng.normal(loc=0.5, scale=0.22, size=n_samples), 0, 1)
    award_to_start_days = rng.integers(0, 45, size=n_samples)

    procurement_method = rng.choice(PROCUREMENT_METHODS, size=n_samples, p=[0.48, 0.20, 0.22, 0.10])
    category = rng.choice(CATEGORIES, size=n_samples, p=[0.20, 0.22, 0.20, 0.23, 0.15])
    supplier_size = rng.choice(SUPPLIER_SIZE, size=n_samples, p=[0.36, 0.42, 0.22])
    region = rng.choice(REGIONS, size=n_samples)

    amount_scaled = (np.log1p(contract_amount) - np.log1p(contract_amount).mean()) / np.log1p(contract_amount).std()
    short_timeline = (planned_delivery_days < 40).astype(float)
    low_bids = (number_of_bids <= 2).astype(float)

    method_effect = np.select(
        [
            procurement_method == "emergency",
            procurement_method == "restricted_tender",
            procurement_method == "framework",
        ],
        [0.70, 0.22, -0.15],
        default=0.0,
    )
    category_effect = np.select(
        [category == "construction", category == "medical", category == "logistics"],
        [0.45, 0.28, 0.18],
        default=0.0,
    )
    size_effect = np.select(
        [supplier_size == "small", supplier_size == "large"],
        [0.22, -0.20],
        default=0.0,
    )

    linear_score = (
        -2.05
        + 0.38 * amount_scaled
        + 1.55 * supplier_past_delay_rate
        + 0.55 * contract_complexity_score
        + 0.35 * short_timeline
        + 0.25 * low_bids
        - 0.48 * market_competition_index
        + 0.18 * prior_dispute_count
        + 0.012 * award_to_start_days
        + method_effect
        + category_effect
        + size_effect
        + rng.normal(0, 0.28, size=n_samples)
    )

    delay_probability = _sigmoid(linear_score)
    delay_risk = rng.binomial(n=1, p=delay_probability)

    return pd.DataFrame(
        {
            "contract_amount": contract_amount.round(2),
            "planned_delivery_days": planned_delivery_days,
            "number_of_bids": number_of_bids,
            "supplier_past_delay_rate": supplier_past_delay_rate.round(3),
            "supplier_contract_count": supplier_contract_count,
            "market_competition_index": market_competition_index.round(3),
            "prior_dispute_count": prior_dispute_count,
            "contract_complexity_score": contract_complexity_score.round(3),
            "award_to_start_days": award_to_start_days,
            "procurement_method": procurement_method,
            "category": category,
            "supplier_size": supplier_size,
            "region": region,
            "delay_risk": delay_risk,
        }
    )


def save_dataset(output_path: str | Path, n_samples: int = 3000, random_state: int = 42) -> Path:
    """Generate and save a synthetic dataset as CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = generate_procurement_data(n_samples=n_samples, random_state=random_state)
    data.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    save_dataset("outputs/synthetic_procurement_data.csv")
