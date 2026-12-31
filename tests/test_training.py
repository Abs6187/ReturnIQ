import numpy as np

from returniq.compare_models import compare
from returniq.train import validation_threshold


def test_saturated_validation_set_respects_capacity():
    scores = np.ones(8, dtype=np.float32)
    _, threshold, rate = validation_threshold(scores, np.ones(8), np.full(8, 500))
    assert rate == 0
    assert not (scores >= threshold).any()


def test_benchmark_uses_mature_holdout_and_fitted_models():
    report, bundle = compare("2026-09-30", 30)
    splits = report["splits"]
    assert splits["test"]["orders"] == 9326
    assert splits["test"]["returns"] == 1439
    assert "delivery_days" not in report["features"]
    assert report["fit_orders_after_smote"] > splits["fit"]["orders"]
    for name in ("xgboost", "mlp"):
        metrics = report["models"][name]
        assert metrics["validation_flag_rate"] <= 0.25
        assert 0 <= metrics["roc_auc"] <= 1
        assert bundle["thresholds"][name] == metrics["threshold"]
        assert bundle[name].n_features_in_ == len(report["features"])
