import numpy as np
import pandas as pd

from returniq.features import (FEATURES, build_training_frame, fit_encoders, inference_frame,
                      split_by_time, transform)


def test_training_frame_schema():
    frame = build_training_frame()
    for col in ["order_id", "category", "returned", "refund_amount", "days_to_return",
                "customer_prior_orders", "customer_prior_returns", "basket_value"]:
        assert col in frame.columns, col
    assert 0.15 < frame["returned"].mean() < 0.30
    returns = frame[frame["returned"] == 1]
    assert (returns["days_to_return"] >= 0).all()


def test_history_is_prior_only():
    frame = build_training_frame().sort_values(["customer_id", "order_date", "order_id"])
    firsts = frame.groupby("customer_id").head(1)
    assert (firsts["customer_prior_orders"] == 0).all()
    assert (firsts["customer_prior_returns"] == 0).all()
    # no row may claim more prior returns than prior orders
    assert (frame["customer_prior_returns"] <= frame["customer_prior_orders"]).all()


def test_time_split_is_chronological():
    frame = build_training_frame()
    train, test = split_by_time(frame, 0.2)
    assert train["order_date"].max() + pd.Timedelta(days=30) < test["order_date"].min()
    assert len(train) > len(test)


def test_encoders_and_transform_shape():
    frame = build_training_frame()
    train, _ = split_by_time(frame, 0.2)
    enc = fit_encoders(train)
    X = transform(train, enc)
    assert list(X.columns) == FEATURES
    assert not X.isna().any().any()
    assert X["category_code"].between(-1, 7).all()


def test_inference_defaults_are_complete():
    frame = build_training_frame()
    train, _ = split_by_time(frame, 0.2)
    enc = fit_encoders(train)
    row = inference_frame({"transaction_value": 1450.0, "item_count": 2,
                           "min_price": 499.0, "max_price": 951.0,
                           "category": "Apparel"}, enc)
    assert list(row.columns) == FEATURES
    assert not row.isna().any().any()
    assert np.isfinite(row.to_numpy()).all()


def test_unknown_category_uses_reserved_code():
    frame = build_training_frame()
    train, _ = split_by_time(frame, 0.2)
    enc = fit_encoders(train)
    row = inference_frame({"transaction_value": 900.0, "category": "Pet Supplies"}, enc)
    assert row.iloc[0]["category_code"] == -1

def test_checkout_fields_exclude_outcomes():
    assert set(FEATURES).isdisjoint({
        "delivery_days", "return_date", "returned", "refund_amount",
        "days_to_return", "return_reason", "category_return_rate",
    })


def test_return_window_and_same_day_history(tmp_path):
    dates = pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-31", "2026-02-02"])
    ids = [1, 2, 3, 4]
    pd.DataFrame(dict(order_id=ids, customer_id=1, order_date=dates,
                      payment_method="COD")).to_csv(tmp_path / "orders.csv", index=False)
    pd.DataFrame(dict(order_id=ids, product_id=1, quantity=1, unit_price=10,
                      line_value=10, discount_pct=0, rating=4, category="Toys")
                 ).to_csv(tmp_path / "order_items.csv", index=False)
    pd.DataFrame(dict(order_id=[1, 2], return_date=["2026-01-31", "2026-02-01"],
                      refund_amount=10)).to_csv(tmp_path / "returns.csv", index=False)
    frame = build_training_frame(tmp_path)
    assert frame["returned"].tolist() == [1, 0, 0, 0]
    assert frame["customer_prior_orders"].tolist() == [0, 0, 2, 3]
    assert frame["customer_prior_returns"].tolist() == [0, 0, 0, 1]
