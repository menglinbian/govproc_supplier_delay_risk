# Methodology

## Research design

This project studies a narrow risk-scoring problem in government procurement supply chains: predicting whether a procurement order is likely to experience supplier delivery delay. The prototype uses synthetic data so that the full workflow can be shared and reproduced without exposing sensitive procurement records.

## Data-generating logic

The synthetic dataset contains structured procurement features that are commonly relevant in public purchasing and supplier-management analysis:

- Contract amount
- Planned delivery days
- Number of bids
- Supplier past delay rate
- Supplier contract history
- Market competition index
- Prior dispute count
- Contract complexity score
- Award-to-start delay
- Procurement method
- Product or service category
- Supplier size
- Region

The binary target, `delay_risk`, is generated from a probabilistic function. Higher risk is associated with factors such as higher past supplier delay rate, emergency procurement, short delivery timeline, higher complexity, lower competition, prior disputes, and selected high-risk categories. Random noise is added to avoid making the classification task deterministic.

## Modeling task

The problem is treated as binary classification:

- Positive class: likely delivery delay
- Negative class: not likely delivery delay

The models estimate a delay-risk score for each procurement record.

## Baseline method

The baseline model is logistic regression with class weighting. It is included because it is simple, fast, interpretable, and appropriate for a first-pass risk model.

## Improved method

The improved model is a random forest classifier. It is still lightweight but can capture non-linear patterns and interactions among procurement features, such as the combined effect of procurement method, contract complexity, supplier history, and market competition.

## Evaluation metrics

The experiment reports:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average precision

For a risk-scoring task, recall, F1-score, ROC-AUC, and average precision are especially useful because they describe how well the model identifies higher-risk cases and ranks cases by risk.

## Reproducibility

The experiment uses fixed random seeds. Running the command below should reproduce the same synthetic data generation process, model training workflow, and output files:

```bash
python experiments/run_experiment.py
```

## Output interpretation

The output metrics compare the baseline and improved model. The prediction sample provides example risk scores for a small set of test records. These outputs should be interpreted as a demonstration of methodology and implementation ability, not as empirical findings about a real procurement system.
