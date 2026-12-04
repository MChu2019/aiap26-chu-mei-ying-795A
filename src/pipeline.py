from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / 'data' / 'bakery.db'
TRAY_SIZE = 12
KEYS = ['outlet_id', 'item_id']
CAT = ['outlet_id', 'item_id', 'location_type']
CALENDAR_NUM = ['dow', 'day', 'month', 'weekofyear', 'weekend', 'public_holiday', 'school_holiday', 'promo']
RECENT_NUM = ['lag_7d', 'prior_7d_mean', 'prior_28d_mean', 'same_weekday_4w_mean']
NUM = CALENDAR_NUM + RECENT_NUM


def read_tables(db_path=DB):
    with sqlite3.connect(db_path) as con:
        sales = pd.read_sql_query('SELECT * FROM sales', con)
        holdout = pd.read_sql_query('SELECT * FROM holdout', con)
    cleaned = []
    for name, df in [('sales', sales), ('holdout', holdout)]:
        df.columns = [c.lower() for c in df.columns]
        # Remove only exact repeated rows. Conflicting records for one key need
        # human review, so fail clearly instead of silently picking a value.
        df = df.drop_duplicates().copy()
        duplicated = df.duplicated(['date', 'outlet_id', 'item_id'], keep=False)
        if duplicated.any():
            sample = df.loc[duplicated, ['date', 'outlet_id', 'item_id']].head(5)
            raise ValueError(f'{name} has conflicting duplicate keys:\n{sample}')
        df['date'] = pd.to_datetime(df['date'])
        cleaned.append(df)
    return cleaned[0], cleaned[1]


def _calendar_features(df):
    x = df.copy()
    x['dow'] = x.date.dt.dayofweek
    x['day'] = x.date.dt.day
    x['month'] = x.date.dt.month
    x['weekofyear'] = x.date.dt.isocalendar().week.astype(int)
    x['weekend'] = (x.dow >= 5).astype(int)
    for col in ['public_holiday', 'school_holiday', 'promo']:
        if col not in x:
            x[col] = 0
        x[col] = x[col].fillna(0)
    for col in CAT:
        if col not in x:
            x[col] = 'unknown'
        x[col] = x[col].fillna('unknown').astype(str)
    return x


def _known_historical_sales(df):
    # Closures are not zero-demand observations. Impossible hand-keyed sales
    # above the delivered quantity are also excluded from lag features.
    capacity = df.trays_received * TRAY_SIZE
    valid_delivery = (df.trays_received > 0) & (df.units_sold <= capacity)
    return df.units_sold.where(valid_delivery)


def _training_features(sales):
    """Build each training row's lags using only dates before that row."""
    x = _calendar_features(sales)
    x = x.sort_values(KEYS + ['date']).reset_index(drop=True)
    x['_known_units'] = _known_historical_sales(x)
    group = x.groupby(KEYS, sort=False)['_known_units']
    x['lag_7d'] = group.shift(7)
    x['prior_7d_mean'] = group.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    x['prior_28d_mean'] = group.transform(lambda s: s.shift(1).rolling(28, min_periods=1).mean())
    same_weekday = x.groupby(KEYS + ['dow'], sort=False)['_known_units']
    x['same_weekday_4w_mean'] = same_weekday.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    return x.drop(columns=['_known_units'])


def _forecast_features(future, history):
    """For a Sunday plan, summarize history only up to the day before forecast starts."""
    x = _calendar_features(future)
    x['_row_order'] = np.arange(len(x))
    origin = x.date.min()
    hist = history[history.date < origin].copy()
    hist['_known_units'] = _known_historical_sales(hist)
    hist['dow'] = hist.date.dt.dayofweek

    recent7 = hist[hist.date >= origin - pd.Timedelta(days=7)]
    recent28 = hist[hist.date >= origin - pd.Timedelta(days=28)]
    stats7 = recent7.groupby(KEYS)['_known_units'].mean().rename('prior_7d_mean')
    stats28 = recent28.groupby(KEYS)['_known_units'].mean().rename('prior_28d_mean')
    same = recent28.groupby(KEYS + ['dow'])['_known_units'].mean().rename('same_weekday_4w_mean').reset_index()
    x = x.merge(stats7, on=KEYS, how='left').merge(stats28, on=KEYS, how='left')
    x = x.merge(same, on=KEYS + ['dow'], how='left')
    # The most recent same-weekday observation is a useful short-memory clue.
    last_same = (recent28.sort_values('date').groupby(KEYS + ['dow'])['_known_units']
                 .last().rename('lag_7d').reset_index())
    x = x.merge(last_same, on=KEYS + ['dow'], how='left')
    return x.sort_values('_row_order').drop(columns=['_row_order'])


def _censored_targets(train):
    """Use sell-outs as lower bounds and estimate the missing tail conservatively.

    For a sold-out row, the recorded sales are a minimum. Add a learned tail gap
    (90th percentile minus median) from similar non-sold-out days. This is an
    explicit imputation because exact lost demand is not recorded.
    """
    capacity = train.trays_received * TRAY_SIZE
    valid = (train.trays_received > 0) & (train.units_sold <= capacity)
    censored = valid & (train.units_sold == capacity)
    exact = train.loc[valid & ~censored].copy()
    exact['_target'] = exact.units_sold.clip(lower=0)
    exact['dow'] = exact.date.dt.dayofweek

    def tail_table(keys):
        result = {}
        for key, group in exact.groupby(keys, sort=False):
            key = key if isinstance(key, tuple) else (key,)
            values = group['_target'].to_numpy(dtype=float)
            gap = max(0.0, float(np.quantile(values, .9) - np.median(values)))
            result[key] = (len(values), gap)
        return result

    outlet_item_day = tail_table(['outlet_id', 'item_id', 'dow'])
    item_day = tail_table(['item_id', 'dow'])
    item_all = tail_table(['item_id'])
    global_gap = max(0.0, float(exact['_target'].quantile(.9) - exact['_target'].median())) if len(exact) else 0.0

    targets = train.units_sold.clip(lower=0).astype(float).to_numpy(copy=True)
    weights = np.where(valid.to_numpy(), 1.0, 0.0)
    # Imputed observations receive half weight to acknowledge uncertainty.
    weights[censored.to_numpy()] = 0.5
    for i in np.flatnonzero(censored.to_numpy()):
        row = train.iloc[i]
        key1 = (row.outlet_id, row.item_id, row.date.dayofweek)
        key2 = (row.item_id, row.date.dayofweek)
        key3 = (row.item_id,)
        if key1 in outlet_item_day and outlet_item_day[key1][0] >= 8:
            gap = outlet_item_day[key1][1]
        elif key2 in item_day and item_day[key2][0] >= 20:
            gap = item_day[key2][1]
        elif key3 in item_all and item_all[key3][0] >= 20:
            gap = item_all[key3][1]
        else:
            gap = global_gap
        targets[i] = float(row.units_sold) + float(gap)
    return targets, weights, valid.to_numpy(), censored.to_numpy()


def _cost_quantile_offsets(train, targets):
    """Save item/outlet/weekday demand spreads for cost-specific tray choices."""
    source = train.copy()
    source['_target'] = targets
    source['dow'] = source.date.dt.dayofweek
    usable = source[source['_target'].notna() & (source.trays_received > 0)]
    def grouped_arrays(keys):
        result = {}
        for key, group in usable.groupby(keys, sort=False):
            key = key if isinstance(key, tuple) else (key,)
            result[key] = np.sort(group['_target'].to_numpy(dtype=float))
        return result
    return {
        'outlet_item_day': grouped_arrays(['outlet_id', 'item_id', 'dow']),
        'item_day': grouped_arrays(['item_id', 'dow']),
        'item': grouped_arrays(['item_id']),
    }


def _quantile_offset(values, q):
    values = np.asarray(values, dtype=float)
    return float(np.quantile(values, q) - np.median(values))


def fit_and_forecast(sales, holdout):
    # Each training sample gets trailing features computed strictly before its date.
    train = _training_features(sales)
    future = _forecast_features(holdout, sales)
    targets, weights, usable, censored = _censored_targets(train)
    train = train.loc[usable].copy().reset_index(drop=True)
    targets = targets[usable]
    weights = weights[usable]
    offsets = _cost_quantile_offsets(train, targets)

    cat = CAT
    numeric = NUM
    preprocessor = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat),
        ('num', SimpleImputer(strategy='median'), numeric),
    ], sparse_threshold=0.0)
    model = make_pipeline(
        preprocessor,
        HistGradientBoostingRegressor(loss='quantile', quantile=.5, max_iter=100,
                                      max_leaf_nodes=15, learning_rate=.08,
                                      min_samples_leaf=40, l2_regularization=1.0,
                                      early_stopping=True, random_state=42),
    )
    model.fit(train[cat + numeric], targets, histgradientboostingregressor__sample_weight=weights)
    median_demand = np.maximum(0, model.predict(future[cat + numeric]))

    prices = future.price_sgd.to_numpy(dtype=float)
    costs = future.unit_cost_sgd.to_numpy(dtype=float)
    q_by_row = np.clip((prices - costs) / np.maximum(prices, 1e-6), .05, .95)
    order_pieces = median_demand.copy()
    for i, row in future.reset_index(drop=True).iterrows():
        q = float(q_by_row[i])
        keys = [
            ('outlet_item_day', (row.outlet_id, row.item_id, row.dow), 8),
            ('item_day', (row.item_id, row.dow), 20),
            ('item', (row.item_id,), 20),
        ]
        for table, key, minimum in keys:
            values = offsets[table].get(key)
            if values is not None and len(values) >= minimum:
                order_pieces[i] += _quantile_offset(values, q)
                break
    order_pieces = np.maximum(0, order_pieces)
    trays = np.maximum(1, np.ceil(order_pieces / TRAY_SIZE).astype(int))
    future['predicted_demand'] = median_demand
    future['trays'] = trays
    return future[['date', 'outlet_id', 'item_id', 'predicted_demand', 'trays']]


def main():
    sales, holdout = read_tables()
    result = fit_and_forecast(sales, holdout)
    result['date'] = result.date.dt.strftime('%Y-%m-%d')
    result.to_csv(ROOT / 'submission.csv', index=False)
    print(f'Wrote {len(result):,} rows to {ROOT / "submission.csv"}')


if __name__ == '__main__':
    main()
