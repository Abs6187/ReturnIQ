"""Return-window eligibility shared by training and outcome measurement."""
from __future__ import annotations

import os
import pandas as pd


def label_outcomes(frame: pd.DataFrame, as_of=None, window_days: int = 30) -> pd.DataFrame:
    """Label fixed-window returns; censor both classes until full follow-up.

    With no explicit cutoff, use the last order date, never the last return event
    (which says nothing about completeness of absent events).
    """
    if not 1 <= window_days <= 365:
        raise ValueError("window_days must be between 1 and 365")
    out = frame.copy()
    cutoff = pd.Timestamp(as_of or os.environ.get("RETURNIQ_AS_OF") or out["order_date"].max())
    if pd.isna(cutoff):
        raise ValueError("an observation cutoff is required for an empty dataset")
    cutoff = cutoff.tz_convert(None) if cutoff.tzinfo else cutoff
    dates = pd.to_datetime(out["order_date"])
    # Actual delivery anchors a delivered-order policy when available; otherwise
    # this is explicitly an order-date policy, not an inferred delivery timestamp.
    start = pd.to_datetime(out["delivery_date"]) if "delivery_date" in out else dates
    if (start < dates).any():
        raise ValueError("delivery dates cannot precede order dates")
    out["label_deadline"] = start + pd.Timedelta(days=window_days)
    mature = out["label_deadline"].lt(cutoff) & dates.le(cutoff)
    event = pd.to_datetime(out["return_date"])
    returned = event.ge(start) & event.le(out["label_deadline"]) & event.le(cutoff)
    out["returned"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[mature, "returned"] = returned[mature].astype(int)
    out["label_status"] = "pending"
    out.loc[mature & returned, "label_status"] = "returned"
    out.loc[mature & ~returned, "label_status"] = "not_returned"
    out.attrs["label_policy"] = {
        "as_of": cutoff.isoformat(), "window_days": window_days,
        "anchor": "delivery_date" if "delivery_date" in out else "order_date",
        "total_orders": len(out), "mature_orders": int(mature.sum()),
        "pending_orders": int((~mature).sum()),
    }
    return out


def mature_split(frame: pd.DataFrame, test_frac: float = 0.20):
    """Later mature orders are held out; fitting labels must predate that period."""
    from .features import split_by_time
    eligible = frame[frame["returned"].notna()].copy()
    eligible["returned"] = eligible["returned"].astype(int)
    return split_by_time(eligible, test_frac)
