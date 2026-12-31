"""Fit the classifier and choose its alert threshold on temporal validation data."""
import numpy as np
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

SEED = 42
INTERVENTION_COST = 125.0
HANDLING_COST = 200.0


def _cost(pred, y, refund, threshold):
    yhat = (pred >= threshold).astype(int)
    fn = int(((y == 1) & (yhat == 0)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum())
    avg_loss = float(np.mean(refund[y == 1]) + HANDLING_COST) if (y == 1).any() else 0.0
    return fn * avg_loss + fp * INTERVENTION_COST, fn, fp, avg_loss


def fitting_masks(train):
    """Reserve the latest training dates for validation, with a label embargo."""
    cutoff = train["order_date"].quantile(0.90)
    fit_mask = ((train["order_date"] < cutoff) & (train["label_deadline"] < cutoff)).to_numpy()
    val_mask = (train["order_date"] >= cutoff).to_numpy()
    if not fit_mask.any() or not val_mask.any():
        raise ValueError("insufficient data after the inner temporal embargo")
    return fit_mask, val_mask


def balance_fitting_data(X_fit, y_fit):
    return SMOTE(random_state=SEED, k_neighbors=5, sampling_strategy=0.5).fit_resample(X_fit, y_fit)


def fit_return_classifier(X_bal, y_bal, X_val, y_val):
    classifier = XGBClassifier(
        n_estimators=800, max_depth=4, learning_rate=0.05, subsample=0.90,
        colsample_bytree=0.70, min_child_weight=1, reg_lambda=1.0,
        scale_pos_weight=1.0, eval_metric="aucpr", early_stopping_rounds=50,
        tree_method="hist", random_state=SEED, n_jobs=4,
    )
    return classifier.fit(X_bal, y_bal, eval_set=[(X_val, y_val)], verbose=False)


def validation_threshold(probabilities, labels, refunds):
    """Minimize validation cost while flagging at most 25% of validation orders."""
    candidates = []
    for threshold in np.arange(10, 96, 5) / 100:
        rate = float((probabilities >= threshold).mean())
        if rate <= 0.25:
            cost = _cost(probabilities, labels, refunds, threshold)[0]
            candidates.append((cost, float(threshold), rate))
    if candidates:
        return min(candidates, key=lambda candidate: candidate[0])
    # A saturated validation set can make every grid value exceed capacity.
    threshold = float(np.nextafter(probabilities.max(), np.asarray(np.inf, dtype=probabilities.dtype)))
    return _cost(probabilities, labels, refunds, threshold)[0], threshold, 0.0
