"""Compare XGBoost and a small MLP without replacing serving artifacts."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.metrics import (auc, average_precision_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .features import FEATURES, build_training_frame, fit_encoders, transform
from .outcomes import label_outcomes, mature_split
from .train import (SEED, balance_fitting_data, fit_return_classifier,
                   fitting_masks, validation_threshold)


def fit_mlp(X_fit, X_bal, y_bal, X_val, y_val):
    """Fit scaling on original fit rows and select an epoch with temporal validation."""
    scaler = StandardScaler().fit(X_fit)
    fitting = scaler.transform(X_bal)
    validation = scaler.transform(X_val)
    model = MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
                          batch_size=256, alpha=0.001, shuffle=False, random_state=SEED)
    rng = np.random.default_rng(SEED)
    best_score, best_epoch, best_model = -1.0, 0, None
    for epoch in range(1, 151):
        order = rng.permutation(len(fitting))
        model.partial_fit(fitting[order], y_bal[order], classes=[0, 1])
        score = average_precision_score(y_val, model.predict_proba(validation)[:, 1])
        if score > best_score + 0.0001:
            best_score, best_epoch, best_model = score, epoch, deepcopy(model)
        if epoch - best_epoch >= 12:
            break
    return scaler, best_model, best_epoch


def evaluate(val_prob, test_prob, y_val, val_refund, y_test):
    _, threshold, val_rate = validation_threshold(val_prob, y_val, val_refund)
    flags = test_prob >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, flags, average="binary", zero_division=0,
    )
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, test_prob)
    return {
        "threshold": threshold,
        "validation_flag_rate": float(val_rate),
        "test_flag_rate": float(flags.mean()),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_test, test_prob)),
        "pr_auc": float(auc(pr_recall, pr_precision)),
        "average_precision": float(average_precision_score(y_test, test_prob)),
    }


def compare(as_of, window_days):
    labeled = label_outcomes(build_training_frame(), as_of, window_days)
    train, test = mature_split(labeled)
    fit_mask, val_mask = fitting_masks(train)
    fitting, validation = train.loc[fit_mask], train.loc[val_mask]
    encoders = fit_encoders(fitting)
    X_fit, X_val, X_test = [transform(frame, encoders)
                           for frame in (fitting, validation, test)]
    y_fit, y_val, y_test = [frame["returned"].to_numpy()
                            for frame in (fitting, validation, test)]
    val_refund = validation["refund_amount"].to_numpy()
    X_bal, y_bal = balance_fitting_data(X_fit, y_fit)
    xgb = fit_return_classifier(X_bal, y_bal, X_val, y_val)
    with threadpool_limits(limits=1, user_api="blas"):
        scaler, mlp, epoch = fit_mlp(X_fit, X_bal, y_bal, X_val, y_val)
    xgb_metrics = evaluate(xgb.predict_proba(X_val)[:, 1], xgb.predict_proba(X_test)[:, 1],
                           y_val, val_refund, y_test)
    mlp_metrics = evaluate(mlp.predict_proba(scaler.transform(X_val))[:, 1],
                           mlp.predict_proba(scaler.transform(X_test))[:, 1],
                           y_val, val_refund, y_test)
    splits = {}
    for name, frame in [("fit", fitting), ("validation", validation), ("test", test)]:
        splits[name] = {
            "orders": len(frame), "returns": int(frame["returned"].sum()),
            "first_order_date": frame["order_date"].min().date().isoformat(),
            "last_order_date": frame["order_date"].max().date().isoformat(),
        }
    report = {
        "dataset": "bundled synthetic ReturnIQ orders",
        "seed": SEED, "label_policy": labeled.attrs["label_policy"], "splits": splits,
        "features": FEATURES,
        "fit_orders_after_smote": len(X_bal),
        "threshold_policy": "validation cost minimization under a 25% validation alert cap",
        "pr_auc_method": "trapezoidal area under the precision-recall curve",
        "versions": {"scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "numpy": np.__version__},
        "models": {
            "xgboost": {"trees": xgb.best_iteration + 1, **xgb_metrics},
            "mlp": {"hidden_layers": [32, 16], "epochs": epoch, **mlp_metrics},
        },
    }
    return report, {"xgboost": xgb, "mlp": mlp, "scaler": scaler, "encoders": encoders,
                    "thresholds": {name: result["threshold"] for name, result in report["models"].items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default="2026-09-30")
    parser.add_argument("--window-days", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "reports/model_comparison.json")
    parser.add_argument("--artifact", type=Path, help="Optional comparison-only model bundle")
    args = parser.parse_args()
    results, bundle = compare(args.as_of, args.window_days)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.artifact:
        args.artifact.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, args.artifact)
    print(json.dumps(results["models"], indent=2))
