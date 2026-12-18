"""Reproduce the ReturnIQ dataset by simulating Indian e-commerce orders and returns.

Writes data/raw/{customers,products,orders,order_items,returns}.csv.
The generator encodes causal structure (COD, discount depth, delivery delay,
bracketing, customer history, category, rating) so a model can learn real signal.
"""
from __future__ import annotations

import os
from datetime import timedelta

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 9_000
N_PRODUCTS = 600
N_ORDERS = 45_000
END_DATE = pd.Timestamp("2026-09-30")
START_DATE = END_DATE - pd.Timedelta(days=729)

CATEGORIES = {
    "Apparel": (0.24, (349, 2999), (3.6, 4.6)),
    "Footwear": (0.12, (599, 4999), (3.5, 4.5)),
    "Electronics": (0.14, (899, 24999), (3.8, 4.7)),
    "Home & Kitchen": (0.14, (299, 6999), (3.7, 4.6)),
    "Beauty": (0.10, (199, 1999), (3.9, 4.8)),
    "Accessories": (0.10, (199, 2499), (3.6, 4.6)),
    "Sports": (0.08, (499, 5999), (3.7, 4.6)),
    "Toys": (0.08, (249, 3499), (3.8, 4.7)),
}

STATES = ["KA", "MH", "TN", "TG", "DL", "GJ", "UP", "WB", "RJ", "KL"]
STATE_WEIGHTS = [0.14, 0.16, 0.11, 0.10, 0.10, 0.08, 0.11, 0.07, 0.07, 0.06]

RETURN_REASONS = {
    "Apparel": ["size too small", "size too large", "fit not as expected", "colour different", "changed mind"],
    "Footwear": ["size too small", "size too large", "not comfortable", "colour different"],
    "Electronics": ["damaged in transit", "not as described", "defective", "changed mind"],
    "Home & Kitchen": ["damaged in transit", "not as described", "changed mind"],
    "Beauty": ["not as described", "allergic reaction", "changed mind"],
    "Accessories": ["not as described", "colour different", "changed mind"],
    "Sports": ["size too small", "not as described", "changed mind"],
    "Toys": ["damaged in transit", "not as described", "changed mind"],
}


def main() -> None:
    rng = np.random.default_rng(SEED)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw = os.path.join(root, "data", "raw")
    os.makedirs(raw, exist_ok=True)

    # ---------------- customers
    signup_offsets = rng.integers(0, 1_100, N_CUSTOMERS)
    customers = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(N_CUSTOMERS)],
        "signup_date": (END_DATE - pd.to_timedelta(signup_offsets, unit="D")).date,
        "state": rng.choice(STATES, size=N_CUSTOMERS, p=STATE_WEIGHTS),
    })

    # ---------------- products
    names = list(CATEGORIES)
    probs = np.array([CATEGORIES[c][0] for c in names])
    probs = probs / probs.sum()
    prod_cat = rng.choice(names, size=N_PRODUCTS, p=probs)
    prices, ratings = [], []
    for cat in prod_cat:
        lo, hi = CATEGORIES[cat][1]
        prices.append(float(np.round(np.exp(rng.uniform(np.log(lo), np.log(hi))), 0)))
        rlo, rhi = CATEGORIES[cat][2]
        ratings.append(float(np.round(rng.uniform(rlo, rhi), 1)))
    products = pd.DataFrame({
        "product_id": [f"P{i:04d}" for i in range(N_PRODUCTS)],
        "category": prod_cat,
        "base_price": prices,
        "rating": ratings,
    })

    # ---------------- orders
    day_offsets = rng.integers(0, 730, N_ORDERS)
    # festival season uplift (Sep-Nov)
    order_dates = pd.to_datetime(START_DATE) + pd.to_timedelta(day_offsets, unit="D")
    order_dates = pd.Series(order_dates).sort_values().reset_index(drop=True)
    # sample extra orders in the festive window to create seasonality
    festive_mask = order_dates.dt.month.isin([9, 10, 11])
    extra_idx = rng.choice(np.where(festive_mask)[0], size=4_000, replace=True)
    order_dates = pd.concat([order_dates, order_dates.iloc[extra_idx]], ignore_index=True).sort_values(ignore_index=True)

    cust_weights = rng.pareto(1.6, N_CUSTOMERS) + 1
    cust_weights = cust_weights / cust_weights.sum()
    order_customers = rng.choice(customers["customer_id"].values, size=len(order_dates), p=cust_weights)

    n_orders = len(order_dates)
    orders = pd.DataFrame({
        "order_id": [f"O{i:06d}" for i in range(n_orders)],
        "customer_id": order_customers,
        "order_date": order_dates.dt.date,
        "payment_method": rng.choice(["COD", "Prepaid"], size=n_orders, p=[0.44, 0.56]),
        "channel": rng.choice(["Marketplace", "Web", "App"], size=n_orders, p=[0.55, 0.25, 0.20]),
    })
    orders["order_date"] = pd.to_datetime(orders["order_date"])
    orders = orders.merge(customers[["customer_id", "state", "signup_date"]], on="customer_id", how="left")
    orders["signup_date"] = pd.to_datetime(orders["signup_date"])
    orders["days_since_signup"] = (orders["order_date"] - orders["signup_date"]).dt.days.clip(lower=0)

    # delivery time depends on state and festive load
    base_delivery = orders["state"].map({"KA": 3, "MH": 3, "TN": 4, "TG": 3, "DL": 4,
                                         "GJ": 4, "UP": 5, "WB": 5, "RJ": 5, "KL": 6}).fillna(5)
    noise = rng.integers(-1, 4, n_orders)
    orders["delivery_days"] = (base_delivery + noise).clip(1, 12).astype(int)
    orders["shipping_fee"] = np.where(rng.random(n_orders) < 0.35, 0,
                                      rng.integers(49, 200, n_orders)).astype(float)

    # ---------------- order items
    item_counts = rng.choice([1, 1, 1, 2, 2, 3, 3, 4], size=n_orders, p=[0.3, 0.2, 0.15, 0.15, 0.1, 0.05, 0.03, 0.02])
    rows = []
    prod_idx = np.arange(N_PRODUCTS)
    for oid, n_items in zip(orders["order_id"], item_counts):
        chosen = rng.choice(prod_idx, size=n_items, replace=False)
        for p in chosen:
            cat = prod_cat[p]
            price = products.at[p, "base_price"]
            disc = float(np.clip(rng.normal(18 if cat in ("Apparel", "Footwear") else 10, 12), 0, 65))
            rows.append((oid, products.at[p, "product_id"], cat, int(rng.choice([1, 1, 1, 2], p=[0.55, 0.25, 0.12, 0.08])),
                         price, round(disc, 1), float(products.at[p, "rating"])))
    items = pd.DataFrame(rows, columns=["order_id", "product_id", "category", "quantity",
                                        "unit_price", "discount_pct", "rating"])
    items["line_value"] = items["quantity"] * items["unit_price"] * (1 - items["discount_pct"] / 100)

    # ---------------- order-level aggregates used by the return process
    agg = items.groupby("order_id").agg(
        basket_value=("line_value", "sum"),
        item_count=("product_id", "count"),
        total_qty=("quantity", "sum"),
        max_price=("unit_price", "max"),
        min_price=("unit_price", "min"),
        avg_price=("unit_price", "mean"),
        avg_discount=("discount_pct", "mean"),
        max_discount=("discount_pct", "max"),
        avg_rating=("rating", "mean"),
    ).reset_index()
    # dominant category = category of the most valuable line
    dominant = (items.sort_values("line_value", ascending=False)
                     .drop_duplicates("order_id")[["order_id", "category"]]
                     .rename(columns={"category": "dominant_category"}))
    agg = agg.merge(dominant, on="order_id", how="left")
    orders = orders.merge(agg, on="order_id", how="left")

    # ---------------- customer history (prior only, no leakage)
    hist = orders.sort_values(["customer_id", "order_date", "order_id"]).copy()
    hist["prior_orders"] = hist.groupby("customer_id").cumcount()
    hist["first_order"] = (hist["prior_orders"] == 0).astype(int)

    # ---------------- return process
    cod = (orders["payment_method"] == "COD").astype(float)
    apparel = orders["dominant_category"].isin(["Apparel", "Footwear"]).astype(float)
    deep_disc = (orders["max_discount"] >= 40).astype(float)
    slow = (orders["delivery_days"] >= 7).astype(float)
    bracket = (orders["total_qty"] >= 3).astype(float)
    first = hist.sort_values(["customer_id", "order_date", "order_id"]).groupby("customer_id").cumcount().reindex(orders.index).fillna(0).eq(0).astype(float)
    prior = hist.set_index("order_id")["prior_orders"].reindex(orders["order_id"]).values
    good_rating = (orders["avg_rating"] >= 4.3).astype(float)
    festive = orders["order_date"].dt.month.isin([9, 10, 11]).astype(float)
    high_value = (orders["basket_value"] >= 2500).astype(float)

    z = (-1.55
         + 1.15 * cod
         + 0.80 * deep_disc
         + 0.75 * apparel
         + 0.55 * slow
         + 0.50 * bracket
         + 0.70 * first
         - 0.55 * np.log1p(prior)
         - 1.05 * good_rating
         + 0.70 * high_value
         + 0.25 * festive
         + 0.18 * (orders["channel"] == "Marketplace").astype(float))
    # scale the intercept so that the base return rate lands near 22%
    p = 1 / (1 + np.exp(-z))
    target_rate = 0.22
    lo, hi = -4.0, 2.0
    for _ in range(50):
        mid = (lo + hi) / 2
        rate = (1 / (1 + np.exp(-(z + mid)))).mean()
        if rate < target_rate:
            lo = mid
        else:
            hi = mid
    p = 1 / (1 + np.exp(-(z + (lo + hi) / 2)))
    returned = (rng.random(n_orders) < p).astype(int)
    orders["returned"] = returned

    # ---------------- returns table
    ret = orders.loc[orders["returned"] == 1].copy()
    lag = rng.integers(1, 11, len(ret))
    ret["return_date"] = (ret["order_date"] + pd.to_timedelta(ret["delivery_days"] + lag, unit="D")).dt.date
    ret["refund_amount"] = np.round(ret["basket_value"] * rng.uniform(0.55, 1.0, len(ret)), 2)

    def reason(row):
        options = RETURN_REASONS[row["dominant_category"]]
        if row["delivery_days"] >= 7 and "damaged in transit" in options:
            return "late delivery" if rng.random() < 0.5 else str(rng.choice(options))
        return str(rng.choice(options))

    ret["return_reason"] = ret.apply(reason, axis=1)
    returns = ret[["order_id", "return_date", "return_reason", "refund_amount"]].copy()

    # ---------------- reviews (noisy sentiment signal)
    POSITIVE_REVIEWS = [
        "Fits perfectly and the fabric feels good.",
        "Great quality for the price, very happy with it.",
        "Exactly as described, works well and feels sturdy.",
        "Loved it, would recommend to others.",
        "Comfortable and true to size, delivery was fast.",
        "Good product, looks premium and was packed well.",
        "Superb value, my second order from this seller.",
        "Nice finish and the colour matches the photos.",
    ]
    MIXED_REVIEWS = [
        "Product is okay but delivery was late by three days.",
        "Quality is decent, though the packaging was crushed.",
        "Looks fine but the colour is slightly different from the photos.",
        "Works as expected, but the price feels a little high.",
        "Average quality, not bad but not great either.",
    ]
    NEGATIVE_REVIEWS = {
        "size": ["Size runs small, ordered M but it feels tight.",
                 "The fit is not as expected, too loose around the waist.",
                 "Ordered my usual size but it was uncomfortable."],
        "damage": ["Arrived damaged, the box was crushed.",
                   "Item was broken on arrival and the packaging was torn.",
                   "Product was scratched and the seal was missing."],
        "quality": ["Fabric feels cheap and the stitching came undone.",
                    "Quality is poor for the price, very disappointed.",
                    "Defective piece, stopped working in two days."],
        "description": ["Colour is different from the photos, not as described.",
                        "Wrong item was shipped, returning it.",
                        "Product does not match the listing photos."],
        "late": ["Delivery was late by a week and no update was shared.",
                 "Delayed delivery, arrived after the event."],
    }

    def issue_bucket(reason_text: str) -> str:
        text = str(reason_text).lower()
        if "size" in text or "fit" in text:
            return "size"
        if "damaged" in text or "defective" in text:
            return "damage"
        if "colour" in text or "described" in text:
            return "description"
        if "late" in text:
            return "late"
        return "quality"

    review_rows = []
    for row in orders.itertuples():
        roll = rng.random()
        if row.returned == 1:
            if roll < 0.55:
                reason = returns.loc[returns["order_id"] == row.order_id, "return_reason"]
                bucket = issue_bucket(reason.iloc[0] if len(reason) else "changed mind")
                body = str(rng.choice(NEGATIVE_REVIEWS[bucket]))
                rating = int(rng.choice([1, 1, 2, 2, 3]))
            elif roll < 0.85:
                body = str(rng.choice(MIXED_REVIEWS))
                rating = int(rng.choice([2, 3, 3]))
            else:
                body = str(rng.choice(POSITIVE_REVIEWS))
                rating = int(rng.choice([3, 4]))
        else:
            if roll < 0.78:
                body = str(rng.choice(POSITIVE_REVIEWS))
                rating = int(rng.choice([4, 4, 5, 5]))
            elif roll < 0.93:
                body = str(rng.choice(MIXED_REVIEWS))
                rating = int(rng.choice([3, 4]))
            else:
                body = str(rng.choice(NEGATIVE_REVIEWS["late"] + NEGATIVE_REVIEWS["quality"]))
                rating = int(rng.choice([2, 3]))
        review_date = row.order_date + pd.Timedelta(days=int(row.delivery_days) + int(rng.integers(1, 7)))
        review_rows.append((f"R{len(review_rows):06d}", row.order_id, row.customer_id,
                            review_date.date(), rating, body))
    reviews = pd.DataFrame(review_rows, columns=["review_id", "order_id", "customer_id",
                                                 "review_date", "rating", "body"])

    # ---------------- write
    customers.to_csv(os.path.join(raw, "customers.csv"), index=False)
    products.to_csv(os.path.join(raw, "products.csv"), index=False)
    orders[["order_id", "customer_id", "order_date", "payment_method", "channel", "state",
            "shipping_fee", "delivery_days", "days_since_signup"]].to_csv(
        os.path.join(raw, "orders.csv"), index=False)
    items[["order_id", "product_id", "category", "quantity", "unit_price",
           "discount_pct", "rating", "line_value"]].to_csv(
        os.path.join(raw, "order_items.csv"), index=False)
    returns.to_csv(os.path.join(raw, "returns.csv"), index=False)
    reviews.to_csv(os.path.join(raw, "reviews.csv"), index=False)

    print(f"customers {len(customers):,} | products {len(products):,} | orders {len(orders):,} "
          f"| items {len(items):,} | returns {len(returns):,} ({len(returns)/len(orders):.1%}) "
          f"| reviews {len(reviews):,}")
    print("window", orders['order_date'].min().date(), "→", orders['order_date'].max().date())
    print("avg days_to_return",
          (pd.to_datetime(returns['return_date']) - orders.set_index('order_id').loc[returns['order_id'], 'order_date'].values).dt.days.mean().round(1))


if __name__ == "__main__":
    main()
