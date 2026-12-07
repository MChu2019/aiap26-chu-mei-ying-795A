#!/usr/bin/env python3
"""
Sinar Bakery – four-week demand forecast & tray recommendation pipeline.

Reads data/bakery.db and writes submission.csv with columns:
    date, outlet_id, item_id, predicted_demand, trays
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("data/bakery.db")
OUTPUT_PATH = Path("submission.csv")
PIECES_PER_TRAY = 12
MIN_TRAYS = 1


def load_data(db_path: Path = DATA_PATH):
    conn = sqlite3.connect(db_path)
    sales = pd.read_sql("SELECT * FROM sales", conn)
    holdout = pd.read_sql("SELECT * FROM holdout", conn)
    conn.close()

    sales["date"] = pd.to_datetime(sales["date"])
    holdout["date"] = pd.to_datetime(holdout["date"])
    return sales, holdout


def clean_and_flag(sales: pd.DataFrame) -> pd.DataFrame:
    """Add capacity, leftover, sold-out and data-problem flags."""
    df = sales.copy()
    df["capacity"] = df["trays_received"] * PIECES_PER_TRAY
    df["leftover"] = df["capacity"] - df["units_sold"]
    df["is_soldout"] = (df["trays_received"] > 0) & (df["units_sold"] >= df["capacity"])
    df["is_data_problem"] = (
        (df["keyed_in"] == 1)
        | (df["trays_received"] == 0)
        | (df["units_sold"] > df["capacity"])
    )
    df["dow"] = df["date"].dt.dayofweek
    return df


def estimate_promo_lift(sales: pd.DataFrame) -> float:
    """
    Robust promo lift estimated per historical promo item, then aggregated.

    I20 (the holdout promo item) has never been promoted in the history,
    so an item-specific lift is unavailable. We therefore:
      1. Build a demand proxy (sold-out days → capacity × 1.10).
      2. Compute the lift separately for each item that ever had a promo.
      3. Take the median across those items (robust to outliers).
    """
    clean = sales[~sales["is_data_problem"]].copy()
    if clean["promo"].sum() < 50:
        return 1.45

    clean["demand_proxy"] = np.where(
        clean["is_soldout"],
        clean["capacity"] * 1.10,
        clean["units_sold"],
    )

    lifts = []
    for item in clean.loc[clean["promo"] == 1, "item_id"].unique():
        sub = clean[clean["item_id"] == item]
        n_promo = (sub["promo"] == 1).sum()
        if n_promo < 50:
            continue
        p_mean = sub.loc[sub["promo"] == 1, "demand_proxy"].mean()
        n_mean = sub.loc[sub["promo"] == 0, "demand_proxy"].mean()
        if n_mean > 0:
            lifts.append(p_mean / n_mean)

    if not lifts:
        return 1.45

    lift = float(np.median(lifts))
    return float(np.clip(lift, 1.30, 1.80))


def build_base_forecast(sales: pd.DataFrame) -> pd.DataFrame:
    """
    Empirical mean demand by (outlet_id, item_id, dow) using only
    clean, non-sold-out observations (removes downward bias).
    """
    clean = sales[~sales["is_data_problem"]].copy()
    uncensored = clean[~clean["is_soldout"]]

    base = (
        uncensored.groupby(["outlet_id", "item_id", "dow"])["units_sold"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "base_demand", "count": "n_obs"})
    )
    return base


def item_economics(sales: pd.DataFrame) -> pd.DataFrame:
    """Price, cost, margin and critical fractile per item."""
    eco = (
        sales.groupby("item_id")
        .agg(price=("price_sgd", "first"), cost=("unit_cost_sgd", "first"))
        .reset_index()
    )
    eco["margin"] = eco["price"] - eco["cost"]
    eco["critical_fractile"] = eco["margin"] / eco["price"]
    return eco


def demand_to_trays(demand: float, critical_fractile: float) -> int:
    """
    Convert a point demand forecast into an integer tray order.

    Treat the point forecast as an approximate median and inflate it
    according to the newsvendor critical fractile under a simple
    normal-demand assumption (sigma ≈ 0.25 * mu).
    Round up to whole trays and enforce the business minimum of 1 tray.
    """
    if demand <= 0 or np.isnan(demand):
        return MIN_TRAYS

    try:
        from scipy.stats import norm
        z = float(norm.ppf(critical_fractile))
    except Exception:
        # Linear approximation around the common 0.75 fractile
        z = 0.67 + (critical_fractile - 0.75) * 2.5

    sigma = 0.25 * demand
    target_units = demand + z * sigma
    trays = int(np.ceil(target_units / PIECES_PER_TRAY))
    return max(trays, MIN_TRAYS)


def run_pipeline(db_path: Path = DATA_PATH, out_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    sales, holdout = load_data(db_path)
    sales = clean_and_flag(sales)

    promo_lift = estimate_promo_lift(sales)
    base = build_base_forecast(sales)
    eco = item_economics(sales)

    holdout = holdout.copy()
    holdout["dow"] = holdout["date"].dt.dayofweek

    pred = holdout.merge(
        base[["outlet_id", "item_id", "dow", "base_demand"]],
        on=["outlet_id", "item_id", "dow"],
        how="left",
    )

    # Fallback hierarchy for rare missing combinations
    global_mean = sales.loc[~sales["is_data_problem"], "units_sold"].mean()
    item_mean = (
        sales.loc[~sales["is_data_problem"]]
        .groupby("item_id")["units_sold"]
        .mean()
        .rename("item_mean")
    )
    pred = pred.merge(item_mean, on="item_id", how="left")
    pred["base_demand"] = pred["base_demand"].fillna(pred["item_mean"]).fillna(global_mean)

    # Apply promo lift (holdout already marks the promo week)
    pred["predicted_demand"] = pred["base_demand"] * np.where(
        pred["promo"] == 1, promo_lift, 1.0
    )

    # Public-holiday adjustment (none in current holdout, but keep the logic)
    pred["predicted_demand"] *= np.where(pred["public_holiday"] == 1, 0.92, 1.0)

    pred["predicted_demand"] = pred["predicted_demand"].round(2)

    # Convert to trays using item-specific critical fractile
    pred = pred.merge(eco[["item_id", "critical_fractile"]], on="item_id", how="left")
    pred["critical_fractile"] = pred["critical_fractile"].fillna(0.75)

    pred["trays"] = [
        demand_to_trays(d, cf)
        for d, cf in zip(pred["predicted_demand"], pred["critical_fractile"])
    ]

    submission = pred[["date", "outlet_id", "item_id", "predicted_demand", "trays"]].copy()
    submission["date"] = submission["date"].dt.strftime("%Y-%m-%d")
    submission = submission.sort_values(["date", "outlet_id", "item_id"]).reset_index(drop=True)

    submission.to_csv(out_path, index=False)
    print(f"Wrote {len(submission):,} rows to {out_path}")
    print(f"Promo lift used: {promo_lift:.3f}")
    print(
        f"Predicted demand – mean: {submission['predicted_demand'].mean():.1f}, "
        f"trays – mean: {submission['trays'].mean():.2f}"
    )
    return submission


if __name__ == "__main__":
    try:
        import scipy  # noqa: F401
    except ImportError:
        print("scipy not found – using approximate z-score fallback")
    run_pipeline()
