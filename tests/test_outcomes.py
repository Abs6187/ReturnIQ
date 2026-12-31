import pandas as pd
import pytest
from returniq.outcomes import label_outcomes, mature_split
from returniq import features


def test_pending_returns_and_nonreturns_are_both_censored():
    frame = pd.DataFrame({
        "order_date": pd.to_datetime(["2026-01-01", "2026-01-25", "2026-01-25", "2026-02-10"]),
        "return_date": pd.to_datetime([None, "2026-01-28", None, None]),
    })
    labeled = label_outcomes(frame, "2026-02-01", 30)
    assert labeled["label_status"].tolist() == ["not_returned", "pending", "pending", "pending"]
    assert labeled["returned"].isna().sum() == 3
    assert labeled.attrs["label_policy"]["pending_orders"] == 3


def test_only_in_window_returns_count_and_deadline_is_inclusive():
    frame = pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"] * 3),
                          "return_date": pd.to_datetime(["2026-01-31", "2026-02-01", "2025-12-31"])})
    assert label_outcomes(frame, "2026-03-01")["returned"].tolist() == [1, 0, 0]
    assert label_outcomes(frame, "2026-01-31")["returned"].isna().all()


def test_actual_delivery_can_anchor_maturity():
    frame = pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"]),
                          "delivery_date": pd.to_datetime(["2026-01-10"]),
                          "return_date": pd.to_datetime([None])})
    assert label_outcomes(frame, "2026-02-05")["label_status"].iloc[0] == "pending"
    assert label_outcomes(frame, "2026-02-05").attrs["label_policy"]["anchor"] == "delivery_date"


def test_conservative_default_does_not_infer_followup_from_last_return(monkeypatch):
    monkeypatch.delenv("RETURNIQ_AS_OF", raising=False)
    frame = pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01", "2026-01-20"]),
                          "return_date": pd.to_datetime(["2026-03-01", None])})
    result = label_outcomes(frame)
    assert result["returned"].isna().all()
    with pytest.raises(ValueError):
        label_outcomes(frame, window_days=0)


def test_training_label_windows_end_before_test_starts():
    dates = pd.date_range("2025-01-01", periods=200)
    frame = pd.DataFrame({"order_date": dates, "return_date": pd.NaT})
    train, test = mature_split(label_outcomes(frame, "2026-01-01"))
    assert train["label_deadline"].max() < test["order_date"].min()


def test_history_excludes_future_and_same_day_return_events(monkeypatch):
    orders = pd.DataFrame({"order_id": ["a", "b", "c", "d"], "customer_id": ["u"] * 4,
                           "order_date": pd.to_datetime(["2026-01-01", "2026-01-05", "2026-01-10", "2026-01-11"]),
                           "payment_method": ["COD"] * 4})
    items = pd.DataFrame({"order_id": orders.order_id, "product_id": ["p"] * 4,
                          "line_value": [100] * 4, "quantity": [1] * 4, "unit_price": [100] * 4,
                          "discount_pct": [0] * 4, "rating": [4] * 4, "category": ["Apparel"] * 4})
    returns = pd.DataFrame({"order_id": ["a"], "return_date": pd.to_datetime(["2026-01-10"]),
                            "refund_amount": [100], "return_reason": ["size too small"]})
    monkeypatch.setattr(features, "load_raw", lambda root: {"orders": orders, "items": items, "returns": returns})
    result = features.build_training_frame()
    assert result.customer_prior_returns.tolist() == [0, 0, 0, 1]
