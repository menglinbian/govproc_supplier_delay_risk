# GovProc Supplier Delay Risk

## Project overview

This repository is a small, reproducible research prototype for predicting supplier delivery delay risk in government procurement supply chains. It uses synthetic procurement-order data that mimics common features in public purchasing records, such as contract amount, category, supplier history, bid competitiveness, procurement method, and delivery timeline.

The project compares a simple baseline model with an improved machine-learning model and reports evaluation metrics that are useful for a risk-scoring task. It is designed to run on a normal laptop within a few minutes.

## Research problem

**Narrow research problem:** Can a lightweight model identify government procurement contracts that are at higher risk of supplier delivery delay before the expected delivery date?

The task is formulated as binary classification:

- `1`: the order is likely to experience delivery delay.
- `0`: the order is unlikely to experience delivery delay.

This is intentionally narrow. The prototype does not attempt to build a full procurement management system, supplier rating platform, or large-scale industry solution.

## Why the topic matters

In digital government and public procurement, late delivery can affect public service continuity, budget execution, emergency readiness, and supply-chain coordination. Early identification of delay risk can support monitoring, prioritization, and follow-up decisions. A small, transparent prototype is useful for testing whether structured procurement data can support practical risk analysis.

## Repository structure

```text
govproc_supplier_delay_risk/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

## Methodology summary

1. Generate synthetic procurement-order data with realistic relationships between procurement attributes and delivery-delay risk.
2. Preprocess numeric and categorical features using a scikit-learn pipeline.
3. Train a baseline logistic regression model.
4. Train an improved random forest model with non-linear feature interactions.
5. Evaluate both models using accuracy, precision, recall, F1-score, ROC-AUC, and average precision.
6. Export a metrics table, prediction samples, and a simple model comparison chart.

## Example output

After running the experiment, outputs are saved to `outputs/`:

```text
outputs/
  metrics.csv
  predictions_sample.csv
  model_comparison.png
```

Example console output:

```text
Generating synthetic procurement data...
Training baseline model...
Training improved model...
Evaluation metrics saved to outputs/metrics.csv
Comparison chart saved to outputs/model_comparison.png
```

## Limitations

This repository uses synthetic data, so the results should not be interpreted as evidence about any real procurement agency, supplier, or contract. The model is intended for methodological demonstration and reproducibility, not direct deployment.

See `docs/limitations.md` for a fuller discussion.

## Future work

Potential extensions include:

- Testing with real open procurement data where delivery outcomes are available.
- Adding time-based validation to better reflect operational forecasting.
- Comparing interpretable models with additional tree-based methods.
- Adding fairness and robustness checks across supplier types or procurement categories.
- Developing a small dashboard for exploratory risk monitoring.

## Disclaimer

This is a research prototype for applied analytics demonstration. It does not claim operational accuracy, real-world adoption, or policy impact.
