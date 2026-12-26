# ReturnIQ checkout features

Run these commands from the repository root with Python 3.10 or newer. Skip generation if the six released CSVs are already in `data/raw/`.

```bash
python -m pip install -r requirements.txt pytest
python data/build_dataset.py
python -m pytest -q tests
```

## Build the matrices

```python
from returniq.features import build_training_frame, fit_encoders, split_by_time, transform

orders = build_training_frame()
train, holdout = split_by_time(orders)
encoders = fit_encoders(train)
X_train = transform(train, encoders)
X_holdout = transform(holdout, encoders)
y_train = train["returned"]
y_holdout = holdout["returned"]
print(X_train.shape, X_holdout.shape)
```

The seeded dataset produces 37,352 training rows and 9,830 holdout rows with 19 features each. The split reserves roughly the newest 20% of orders for evaluation. It excludes 1,818 intervening orders from both matrices so every training label has a full 30 days to mature before evaluation begins.

## Timing rules

- A recorded return from day 0 through day 30 after checkout counts as a positive label. The simulator supplies complete outcomes. For live data, wait for the full observation window before treating an absent return as negative.
- Customer history counts orders and qualifying returns strictly before the checkout date. Same-day events are excluded because the dataset lacks timestamps.
- The joined frame retains outcomes for analysis. Use `transform` to select checkout features. Realized delivery time, refunds, reviews and return labels stay outside the matrix.
- Numeric defaults come from the training set. Unknown categories use code -1. Use `inference_frame(payload, encoders)` for a single checkout with the same column order.
