from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

try:
    from lightgbm import LGBMRegressor
except ImportError:  # pragma: no cover
    LGBMRegressor = None

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover
    XGBRegressor = None

try:
    from catboost import CatBoostRegressor
except ImportError:  # pragma: no cover
    CatBoostRegressor = None


DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
SALES_PATH = DATA_DIR / "sales.csv"
SUBMISSION_TEMPLATE_PATH = DATA_DIR / "sample_submission.csv"
NOTEBOOK_PATH = DATA_DIR / "baseline.ipynb"

SUBMISSION_PATH = OUTPUT_DIR / "submission.csv"
METRICS_PATH = OUTPUT_DIR / "validation_metrics.json"
MODEL_COMPARISON_PATH = OUTPUT_DIR / "model_comparison.json"
FEATURE_STORE_PATH = OUTPUT_DIR / "daily_feature_store.csv"

TARGETS = ["Revenue", "COGS"]
TARGET_WEIGHTS = {"Revenue": 0.6, "COGS": 0.4}
TARGET_LAGS = [1, 7, 14, 28, 56, 91, 182, 365, 730]
TARGET_ROLL_WINDOWS = [7, 14, 28, 56, 91, 182]
MIN_HISTORY_DAYS = max(TARGET_LAGS)

FEATURE_SETS = ["baseline", "target_only", "commerce", "commerce_inventory", "full", "extended"]
TARGET_TRANSFORMS = ["raw", "log", "residual"]
ENSEMBLES = ["none", "weighted", "ridge"]
CALIBRATIONS = ["none", "linear", "auto"]
CV_SCHEMES = ["leaderboard"]
STRATEGIES = ["baseline_only", "residual"]

LEADERBOARD_FOLDS = [
    {"label": "lb_a", "train_end": "2019-12-31", "valid_start": "2020-01-01", "valid_end": "2021-07-01", "weight": 0.20},
    {"label": "lb_b", "train_end": "2020-12-31", "valid_start": "2021-01-01", "valid_end": "2022-07-02", "weight": 0.30},
    {"label": "lb_c", "train_end": "2021-12-31", "valid_start": "2022-01-01", "valid_end": "2023-06-30", "weight": 0.50},
]


@dataclass
class FoldSpec:
    label: str
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    weight: float


@dataclass
class ModelArtifacts:
    name: str
    feature_columns: List[str]
    estimator: object


@dataclass
class CalibrationSpec:
    method: str
    coef: Optional[float] = None
    intercept: Optional[float] = None


@dataclass
class TargetRunArtifacts:
    target: str
    strategy: str
    transform: str
    feature_set: str
    model_names: List[str]
    ensemble: str
    ensemble_weights: Dict[str, float]
    models: List[ModelArtifacts]
    calibration: CalibrationSpec
    training_rows: int
    feature_columns: List[str]


def safe_divide(a: float, b: float) -> float:
    if abs(b) < 1e-9:
        return 0.0
    return float(a / b)


def compute_residual_baseline_components(history_values: Sequence[float]) -> Tuple[float, float, float]:
    anchor = 0.6 * float(history_values[-365]) + 0.4 * float(history_values[-730])
    recent_28 = float(np.mean(history_values[-28:]))
    prev_28 = float(np.mean(history_values[-393:-365]))
    recent_56 = float(np.mean(history_values[-56:]))
    prev_56 = float(np.mean(history_values[-421:-365]))
    trend_28 = safe_divide(recent_28, prev_28)
    trend_56 = safe_divide(recent_56, prev_56)
    growth = float(np.clip(0.5 * trend_28 + 0.5 * trend_56, 0.75, 1.35))
    return anchor * growth, anchor, growth


def compute_residual_baseline_series(values: Sequence[float]) -> Tuple[List[float], List[float], List[float]]:
    baseline_preds: List[float] = [np.nan] * len(values)
    anchors: List[float] = [np.nan] * len(values)
    growths: List[float] = [np.nan] * len(values)
    for idx in range(730, len(values)):
        baseline_pred, anchor, growth = compute_residual_baseline_components(values[:idx])
        baseline_preds[idx] = baseline_pred
        anchors[idx] = anchor
        growths[idx] = growth
    return baseline_preds, anchors, growths


def parse_folds(cv_scheme: str) -> List[FoldSpec]:
    if cv_scheme != "leaderboard":
        raise ValueError(f"Unsupported cv scheme: {cv_scheme}")
    return [
        FoldSpec(
            label=item["label"],
            train_end=pd.Timestamp(item["train_end"]),
            valid_start=pd.Timestamp(item["valid_start"]),
            valid_end=pd.Timestamp(item["valid_end"]),
            weight=float(item["weight"]),
        )
        for item in LEADERBOARD_FOLDS
    ]


def load_all_data() -> Dict[str, pd.DataFrame]:
    sales = pd.read_csv(SALES_PATH, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    expected_range = pd.date_range(sales["Date"].min(), sales["Date"].max(), freq="D")
    if len(expected_range) != len(sales):
        raise ValueError("sales.csv must contain a continuous daily range.")

    data = {
        "sales": sales,
        "submission": pd.read_csv(SUBMISSION_TEMPLATE_PATH, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True),
        "orders": pd.read_csv(DATA_DIR / "orders.csv", parse_dates=["order_date"], low_memory=False),
        "order_items": pd.read_csv(DATA_DIR / "order_items.csv", low_memory=False),
        "payments": pd.read_csv(DATA_DIR / "payments.csv", low_memory=False),
        "inventory": pd.read_csv(DATA_DIR / "inventory.csv", parse_dates=["snapshot_date"], low_memory=False),
        "geography": pd.read_csv(DATA_DIR / "geography.csv", low_memory=False),
        "customers": pd.read_csv(DATA_DIR / "customers.csv", parse_dates=["signup_date"], low_memory=False),
        "products": pd.read_csv(DATA_DIR / "products.csv", low_memory=False),
        "promotions": pd.read_csv(DATA_DIR / "promotions.csv", parse_dates=["start_date", "end_date"], low_memory=False),
        "returns": pd.read_csv(DATA_DIR / "returns.csv", parse_dates=["return_date"], low_memory=False),
        "reviews": pd.read_csv(DATA_DIR / "reviews.csv", parse_dates=["review_date"], low_memory=False),
        "shipments": pd.read_csv(DATA_DIR / "shipments.csv", parse_dates=["ship_date", "delivery_date"], low_memory=False),
        "web_traffic": pd.read_csv(DATA_DIR / "web_traffic.csv", parse_dates=["date"], low_memory=False),
    }
    return data


def add_ratio_columns(frame: pd.DataFrame, num_col: str, den_col: str, out_col: str) -> None:
    denominator = frame[den_col].replace(0, np.nan)
    frame[out_col] = frame[num_col] / denominator
    frame[out_col] = frame[out_col].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def aggregate_category_shares(frame: pd.DataFrame, date_col: str, category_col: str, prefix: str, top_k: int = 4) -> pd.DataFrame:
    working = frame[[date_col, category_col]].copy()
    working[category_col] = working[category_col].fillna("unknown").astype(str).str.lower()
    top_values = working[category_col].value_counts().head(top_k).index.tolist()
    working[category_col] = working[category_col].where(working[category_col].isin(top_values), "other")
    counts = (
        working.groupby([date_col, category_col]).size().unstack(fill_value=0).sort_index(axis=1)
    )
    totals = counts.sum(axis=1).replace(0, np.nan)
    shares = counts.div(totals, axis=0).fillna(0.0).reset_index()
    rename_map = {col: f"{prefix}_{col}_share" for col in shares.columns if col != date_col}
    return shares.rename(columns=rename_map)


def build_promotions_daily(promotions: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for _, promo in promotions.iterrows():
        for active_date in pd.date_range(promo["start_date"], promo["end_date"], freq="D"):
            rows.append(
                {
                    "Date": active_date,
                    "promo_discount_value": float(promo["discount_value"]),
                    "promo_stackable_flag": float(promo["stackable_flag"]),
                    "promo_min_order_value": float(promo["min_order_value"]),
                    "promo_type": str(promo["promo_type"]).lower(),
                    "promo_channel": str(promo["promo_channel"]).lower(),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["Date"])
    active = pd.DataFrame(rows)
    summary = active.groupby("Date").agg(
        promo_active_count=("promo_discount_value", "size"),
        promo_discount_mean=("promo_discount_value", "mean"),
        promo_discount_sum=("promo_discount_value", "sum"),
        promo_stackable_ratio=("promo_stackable_flag", "mean"),
        promo_min_order_mean=("promo_min_order_value", "mean"),
    )
    type_shares = aggregate_category_shares(active, "Date", "promo_type", "promo_type")
    channel_shares = aggregate_category_shares(active, "Date", "promo_channel", "promo_channel")
    return (
        summary.reset_index()
        .merge(type_shares, on="Date", how="left")
        .merge(channel_shares, on="Date", how="left")
        .fillna(0.0)
    )


def build_daily_feature_store(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    sales = data["sales"].copy()
    base = pd.DataFrame({"Date": pd.date_range(sales["Date"].min(), sales["Date"].max(), freq="D")})
    base = base.merge(sales, on="Date", how="left")

    orders = data["orders"].copy()
    order_items = data["order_items"].copy()
    payments = data["payments"].copy()
    inventory = data["inventory"].copy()
    promotions = data["promotions"].copy()
    returns = data["returns"].copy()
    reviews = data["reviews"].copy()
    shipments = data["shipments"].copy()
    web_traffic = data["web_traffic"].copy()

    order_daily = orders.groupby("order_date").agg(
        ord_order_count=("order_id", "count"),
        ord_customer_count=("customer_id", "nunique"),
        ord_zip_count=("zip", "nunique"),
    ).reset_index().rename(columns={"order_date": "Date"})
    for category, prefix in [("order_status", "ord_status"), ("device_type", "ord_device"), ("order_source", "ord_source"), ("payment_method", "ord_payment")]:
        order_daily = order_daily.merge(
            aggregate_category_shares(orders, "order_date", category, prefix).rename(columns={"order_date": "Date"}),
            on="Date",
            how="left",
        )

    order_items_with_date = order_items.merge(orders[["order_id", "order_date"]], on="order_id", how="left")
    item_daily = order_items_with_date.groupby("order_date").agg(
        oi_quantity_sum=("quantity", "sum"),
        oi_discount_sum=("discount_amount", "sum"),
        oi_unit_price_mean=("unit_price", "mean"),
        oi_product_count=("product_id", "nunique"),
        oi_promo_count=("promo_id", lambda s: s.notna().sum()),
        oi_promo2_count=("promo_id_2", lambda s: s.notna().sum()),
    ).reset_index().rename(columns={"order_date": "Date"})

    payment_daily = payments.merge(orders[["order_id", "order_date"]], on="order_id", how="left").groupby("order_date").agg(
        pay_payment_value_sum=("payment_value", "sum"),
        pay_installments_mean=("installments", "mean"),
    ).reset_index().rename(columns={"order_date": "Date"})

    shipment_daily = shipments.merge(orders[["order_id", "order_date"]], on="order_id", how="left")
    shipment_daily["ship_lag_days"] = (shipment_daily["ship_date"] - shipment_daily["order_date"]).dt.days.clip(lower=0)
    shipment_daily["delivery_lag_days"] = (shipment_daily["delivery_date"] - shipment_daily["ship_date"]).dt.days.clip(lower=0)
    shipment_daily = shipment_daily.groupby("ship_date").agg(
        ship_shipping_fee_sum=("shipping_fee", "sum"),
        ship_ship_lag_mean=("ship_lag_days", "mean"),
        ship_delivery_lag_mean=("delivery_lag_days", "mean"),
    ).reset_index().rename(columns={"ship_date": "Date"})

    return_daily = returns.groupby("return_date").agg(
        ret_return_qty_sum=("return_quantity", "sum"),
        ret_refund_sum=("refund_amount", "sum"),
        ret_order_count=("order_id", "nunique"),
    ).reset_index().rename(columns={"return_date": "Date"})

    review_daily = reviews.copy()
    review_daily["low_rating"] = (review_daily["rating"] <= 2).astype(float)
    review_daily = review_daily.groupby("review_date").agg(
        revw_review_count=("review_id", "count"),
        revw_rating_mean=("rating", "mean"),
        revw_low_rating_ratio=("low_rating", "mean"),
    ).reset_index().rename(columns={"review_date": "Date"})

    inventory_daily = inventory.groupby("snapshot_date").agg(
        inv_stock_on_hand_sum=("stock_on_hand", "sum"),
        inv_units_received_sum=("units_received", "sum"),
        inv_units_sold_sum=("units_sold", "sum"),
        inv_stockout_days_sum=("stockout_days", "sum"),
        inv_days_of_supply_mean=("days_of_supply", "mean"),
        inv_fill_rate_mean=("fill_rate", "mean"),
        inv_stockout_flag_ratio=("stockout_flag", "mean"),
        inv_overstock_flag_ratio=("overstock_flag", "mean"),
        inv_reorder_flag_ratio=("reorder_flag", "mean"),
        inv_sell_through_mean=("sell_through_rate", "mean"),
    ).reset_index().rename(columns={"snapshot_date": "Date"})

    web_daily = web_traffic.groupby("date").agg(
        web_sessions_sum=("sessions", "sum"),
        web_unique_visitors_sum=("unique_visitors", "sum"),
        web_page_views_sum=("page_views", "sum"),
        web_bounce_rate_mean=("bounce_rate", "mean"),
        web_session_duration_mean=("avg_session_duration_sec", "mean"),
    ).reset_index().rename(columns={"date": "Date"})
    web_daily = web_daily.merge(
        aggregate_category_shares(web_traffic, "date", "traffic_source", "web_source").rename(columns={"date": "Date"}),
        on="Date",
        how="left",
    )

    promo_daily = build_promotions_daily(promotions)

    feature_store = base
    for daily in [order_daily, item_daily, payment_daily, shipment_daily, return_daily, review_daily, inventory_daily, web_daily, promo_daily]:
        feature_store = feature_store.merge(daily, on="Date", how="left")

    for numeric_col in feature_store.columns:
        if numeric_col == "Date":
            continue
        feature_store[numeric_col] = pd.to_numeric(feature_store[numeric_col], errors="coerce")

    feature_store = feature_store.fillna(0.0)
    add_ratio_columns(feature_store, "pay_payment_value_sum", "ord_order_count", "pay_value_per_order")
    add_ratio_columns(feature_store, "oi_discount_sum", "ord_order_count", "oi_discount_per_order")
    add_ratio_columns(feature_store, "ret_refund_sum", "pay_payment_value_sum", "ret_refund_to_payment")
    add_ratio_columns(feature_store, "ship_shipping_fee_sum", "ord_order_count", "ship_fee_per_order")
    add_ratio_columns(feature_store, "Revenue", "COGS", "margin_revenue_to_cogs")
    feature_store["margin_gross"] = feature_store["Revenue"] - feature_store["COGS"]
    return feature_store.sort_values("Date").reset_index(drop=True)


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    dates = out["Date"]
    out["dow"] = dates.dt.dayofweek.astype(float)
    out["weekofyear"] = dates.dt.isocalendar().week.astype(float)
    out["month"] = dates.dt.month.astype(float)
    out["quarter"] = dates.dt.quarter.astype(float)
    out["dayofmonth"] = dates.dt.day.astype(float)
    out["dayofyear"] = dates.dt.dayofyear.astype(float)
    out["is_weekend"] = dates.dt.dayofweek.isin([5, 6]).astype(float)
    out["is_month_start"] = dates.dt.is_month_start.astype(float)
    out["is_month_end"] = dates.dt.is_month_end.astype(float)
    out["year_idx"] = (dates.dt.year - dates.dt.year.min()).astype(float)

    annual_angle = 2 * np.pi * out["dayofyear"] / 365.25
    weekly_angle = 2 * np.pi * out["dow"] / 7.0
    out["sin_year_1"] = np.sin(annual_angle)
    out["cos_year_1"] = np.cos(annual_angle)
    out["sin_year_2"] = np.sin(2 * annual_angle)
    out["cos_year_2"] = np.cos(2 * annual_angle)
    out["sin_week_1"] = np.sin(weekly_angle)
    out["cos_week_1"] = np.cos(weekly_angle)

    out["is_new_year_window"] = ((dates.dt.month == 1) & (dates.dt.day <= 7)).astype(float)
    out["is_valentine_window"] = ((dates.dt.month == 2) & (dates.dt.day.between(10, 16))).astype(float)
    out["is_mid_year_sale_window"] = ((dates.dt.month == 7) & (dates.dt.day.between(1, 15))).astype(float)
    out["is_black_friday_window"] = ((dates.dt.month == 11) & (dates.dt.day >= 20)).astype(float)
    out["is_holiday_window"] = ((dates.dt.month == 12) & (dates.dt.day >= 10)).astype(float)
    return out


def feature_family_columns(feature_store: pd.DataFrame) -> Dict[str, List[str]]:
    excluded = {"Date", "Revenue", "COGS"}
    families = {
        "commerce": [col for col in feature_store.columns if col.startswith(("ord_", "oi_", "pay_"))],
        "inventory_promo": [col for col in feature_store.columns if col.startswith(("inv_", "promo_"))],
        "cx_logistics": [col for col in feature_store.columns if col.startswith(("ret_", "revw_", "ship_"))],
        "web": [col for col in feature_store.columns if col.startswith("web_")],
    }
    for name in families:
        families[name] = [col for col in families[name] if col not in excluded]
    return families


def selected_auxiliary_columns(feature_store: pd.DataFrame, feature_set: str) -> List[str]:
    families = feature_family_columns(feature_store)
    if feature_set in {"baseline", "target_only"}:
        chosen_families: List[str] = []
    elif feature_set == "commerce":
        chosen_families = ["commerce"]
    elif feature_set in {"commerce_inventory", "extended"}:
        chosen_families = ["commerce", "inventory_promo"]
    elif feature_set == "full":
        chosen_families = ["commerce", "inventory_promo", "cx_logistics", "web"]
    else:
        raise ValueError(f"Unsupported feature set: {feature_set}")

    selected: List[str] = []
    for family in chosen_families:
        selected.extend(families[family])
    return sorted(set(selected))


def build_supervised_frame(feature_store: pd.DataFrame, target: str, feature_set: str, transform: str, cutoff_date: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    other_target = "COGS" if target == "Revenue" else "Revenue"
    raw_feature_columns = [col for col in feature_store.columns if col not in {"Date", "Revenue", "COGS"}]
    frame = feature_store.copy()
    if cutoff_date is not None:
        frame = frame[frame["Date"] <= cutoff_date].copy()
    frame = add_calendar_features(frame)

    target_series = frame[target].astype(float)
    other_series = frame[other_target].astype(float)
    baseline_pred, baseline_anchor, baseline_growth = compute_residual_baseline_series(target_series.tolist())
    frame["baseline_pred"] = baseline_pred
    frame["baseline_anchor"] = baseline_anchor
    frame["baseline_growth"] = baseline_growth
    frame["target_anchor"] = frame["baseline_anchor"]
    frame["target_margin_anchor"] = frame["baseline_anchor"] - (0.6 * other_series.shift(365) + 0.4 * other_series.shift(730))
    frame["baseline_to_anchor_ratio"] = frame["baseline_pred"] / frame["baseline_anchor"].replace(0, np.nan)
    for lag in TARGET_LAGS:
        frame[f"target_lag_{lag}"] = target_series.shift(lag)
        frame[f"other_target_lag_{lag}"] = other_series.shift(lag)
    shifted_target = target_series.shift(1)
    shifted_other = other_series.shift(1)
    for window in TARGET_ROLL_WINDOWS:
        frame[f"target_roll_mean_{window}"] = shifted_target.rolling(window, min_periods=window).mean()
        frame[f"target_roll_std_{window}"] = shifted_target.rolling(window, min_periods=window).std()
        frame[f"other_target_roll_mean_{window}"] = shifted_other.rolling(window, min_periods=window).mean()
    frame["target_roll_median_28"] = shifted_target.rolling(28, min_periods=28).median()
    frame["target_growth_7"] = frame["target_lag_1"] / target_series.shift(8).replace(0, np.nan) - 1.0
    frame["target_growth_28"] = frame["target_lag_1"] / target_series.shift(29).replace(0, np.nan) - 1.0
    frame["target_yoy_ratio"] = frame["target_lag_365"] / frame["target_lag_730"].replace(0, np.nan)
    frame["margin_lag_1"] = (target_series - other_series).shift(1)
    frame["margin_lag_365"] = (target_series - other_series).shift(365)
    frame["ratio_lag_1"] = target_series.shift(1) / other_series.shift(1).replace(0, np.nan)
    frame["ratio_lag_365"] = target_series.shift(365) / other_series.shift(365).replace(0, np.nan)
    frame["baseline_error_lag365"] = target_series.shift(365) - frame["baseline_pred"].shift(365)

    aux_columns = selected_auxiliary_columns(feature_store, feature_set)
    for col in aux_columns:
        lag365 = frame[col].shift(365)
        lag730 = frame[col].shift(730)
        frame[f"{col}_lag365"] = lag365
        frame[f"{col}_lag730"] = lag730
        frame[f"{col}_proj"] = 0.65 * lag365.fillna(lag730) + 0.35 * lag730.fillna(lag365)
        frame[f"{col}_ratio_365_730"] = lag365 / lag730.replace(0, np.nan)

    if transform == "raw":
        frame["target_value"] = frame[target]
    elif transform == "log":
        frame["target_value"] = np.log1p(frame[target].clip(lower=0.0))
    elif transform == "residual":
        frame["target_value"] = frame[target] - frame["baseline_pred"]
    else:
        raise ValueError(f"Unsupported transform: {transform}")

    frame = frame.drop(columns=raw_feature_columns, errors="ignore")
    frame = frame.dropna(axis=1, how="all")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    required_columns = [
        "baseline_pred",
        "baseline_anchor",
        "baseline_growth",
        "target_lag_730",
        "other_target_lag_730",
        "target_roll_mean_182",
        "target_roll_std_182",
        "other_target_roll_mean_182",
    ]
    frame = frame.dropna(subset=[col for col in required_columns if col in frame.columns])
    frame = frame.fillna(0.0).reset_index(drop=True)
    return frame


def feature_columns_from_frame(frame: pd.DataFrame) -> List[str]:
    excluded = {"Date", "Revenue", "COGS", "target_value"}
    return [col for col in frame.columns if col not in excluded]


def make_estimator(model_name: str) -> object:
    if model_name == "lgbm":
        if LGBMRegressor is None:
            raise RuntimeError("LightGBM is not installed.")
        return LGBMRegressor(
            objective="l1",
            n_estimators=700,
            learning_rate=0.025,
            num_leaves=48,
            min_child_samples=20,
            feature_fraction=0.85,
            bagging_fraction=0.85,
            bagging_freq=1,
            lambda_l1=0.5,
            lambda_l2=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
    if model_name == "xgb":
        if XGBRegressor is None:
            raise RuntimeError("XGBoost is not installed.")
        return XGBRegressor(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=6,
            min_child_weight=2,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.2,
            reg_lambda=1.0,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )
    if model_name == "cat":
        if CatBoostRegressor is None:
            raise RuntimeError("CatBoost is not installed.")
        return CatBoostRegressor(
            iterations=500,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=4.0,
            loss_function="MAE",
            random_seed=42,
            verbose=False,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def train_models(train_frame: pd.DataFrame, model_names: Sequence[str]) -> List[ModelArtifacts]:
    features = feature_columns_from_frame(train_frame)
    X_train = train_frame[features]
    y_train = train_frame["target_value"]
    artifacts: List[ModelArtifacts] = []
    for model_name in model_names:
        estimator = make_estimator(model_name)
        estimator.fit(X_train, y_train)
        artifacts.append(ModelArtifacts(name=model_name, feature_columns=features, estimator=estimator))
    return artifacts


def inverse_transform_prediction(raw_prediction: float, transform: str, baseline_value: float) -> float:
    if transform == "raw":
        return max(raw_prediction, 0.0)
    if transform == "log":
        return max(float(np.expm1(raw_prediction)), 0.0)
    if transform == "residual":
        return max(baseline_value + raw_prediction, 0.0)
    raise ValueError(f"Unsupported transform: {transform}")


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def auxiliary_projection(date_value: pd.Timestamp, known_aux: pd.DataFrame, aux_col: str, known_end: pd.Timestamp) -> Tuple[float, float, float, float]:
    lag365_date = date_value - pd.Timedelta(days=365)
    lag730_date = date_value - pd.Timedelta(days=730)

    lag365 = np.nan
    lag730 = np.nan
    if lag365_date <= known_end and lag365_date in known_aux.index:
        lag365 = float(known_aux.at[lag365_date, aux_col])
    if lag730_date <= known_end and lag730_date in known_aux.index:
        lag730 = float(known_aux.at[lag730_date, aux_col])

    if np.isnan(lag365) and np.isnan(lag730):
        fallback = 0.0
    elif np.isnan(lag365):
        fallback = lag730
    elif np.isnan(lag730):
        fallback = lag365
    else:
        fallback = 0.65 * lag365 + 0.35 * lag730
    ratio = safe_divide(lag365 if not np.isnan(lag365) else fallback, lag730 if not np.isnan(lag730) else (fallback if fallback != 0 else 1.0))
    return (
        fallback if np.isnan(lag365) else lag365,
        fallback if np.isnan(lag730) else lag730,
        fallback,
        ratio,
    )


def build_prediction_row(
    date_value: pd.Timestamp,
    target: str,
    revenue_history: List[float],
    cogs_history: List[float],
    known_aux: pd.DataFrame,
    known_end: pd.Timestamp,
    feature_set: str,
) -> Dict[str, float]:
    current = pd.DataFrame({"Date": [date_value]})
    row = add_calendar_features(current).iloc[0].to_dict()

    target_history = revenue_history if target == "Revenue" else cogs_history
    other_history = cogs_history if target == "Revenue" else revenue_history
    baseline_pred, baseline_anchor, baseline_growth = compute_residual_baseline_components(target_history)
    row["baseline_pred"] = baseline_pred
    row["baseline_anchor"] = baseline_anchor
    row["baseline_growth"] = baseline_growth
    row["target_anchor"] = baseline_anchor
    row["target_margin_anchor"] = baseline_anchor - (0.6 * other_history[-365] + 0.4 * other_history[-730])
    row["baseline_to_anchor_ratio"] = safe_divide(baseline_pred, baseline_anchor)

    for lag in TARGET_LAGS:
        row[f"target_lag_{lag}"] = target_history[-lag]
        row[f"other_target_lag_{lag}"] = other_history[-lag]

    for window in TARGET_ROLL_WINDOWS:
        row[f"target_roll_mean_{window}"] = float(np.mean(target_history[-window:]))
        row[f"target_roll_std_{window}"] = float(np.std(target_history[-window:]))
        row[f"other_target_roll_mean_{window}"] = float(np.mean(other_history[-window:]))

    row["target_roll_median_28"] = float(np.median(target_history[-28:]))
    row["target_growth_7"] = safe_divide(target_history[-1], target_history[-8]) - 1.0
    row["target_growth_28"] = safe_divide(target_history[-1], target_history[-29]) - 1.0
    row["target_yoy_ratio"] = safe_divide(target_history[-365], target_history[-730])
    row["margin_lag_1"] = target_history[-1] - other_history[-1]
    row["margin_lag_365"] = target_history[-365] - other_history[-365]
    row["ratio_lag_1"] = safe_divide(target_history[-1], other_history[-1])
    row["ratio_lag_365"] = safe_divide(target_history[-365], other_history[-365])
    row["baseline_error_lag365"] = target_history[-365] - row["baseline_pred"]

    for aux_col in selected_auxiliary_columns(known_aux.reset_index(), feature_set):
        lag365, lag730, proj, ratio = auxiliary_projection(date_value, known_aux, aux_col, known_end)
        row[f"{aux_col}_lag365"] = lag365
        row[f"{aux_col}_lag730"] = lag730
        row[f"{aux_col}_proj"] = proj
        row[f"{aux_col}_ratio_365_730"] = ratio

    return row


def fit_ensemble_weights(base_predictions: Dict[str, np.ndarray], actual: np.ndarray, ensemble: str) -> Dict[str, float]:
    model_names = list(base_predictions)
    if ensemble == "none" or len(model_names) == 1:
        return {name: 1.0 if idx == 0 else 0.0 for idx, name in enumerate(model_names)}

    pred_matrix = np.column_stack([base_predictions[name] for name in model_names])
    if ensemble == "weighted":
        maes = np.array([mean_absolute_error(actual, base_predictions[name]) for name in model_names], dtype=float)
        scores = 1.0 / np.maximum(maes, 1.0)
        weights = scores / scores.sum()
    elif ensemble == "ridge":
        ridge = Ridge(alpha=1.0, fit_intercept=False, positive=True)
        ridge.fit(pred_matrix, actual)
        raw_weights = ridge.coef_.astype(float)
        if np.allclose(raw_weights.sum(), 0.0):
            raw_weights = np.ones_like(raw_weights)
        weights = np.maximum(raw_weights, 0.0)
        weights = weights / weights.sum()
    else:
        raise ValueError(f"Unsupported ensemble: {ensemble}")
    return {name: float(weight) for name, weight in zip(model_names, weights)}


def apply_ensemble(base_predictions: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    total = None
    for name, values in base_predictions.items():
        weighted = np.asarray(values, dtype=float) * float(weights.get(name, 0.0))
        total = weighted if total is None else total + weighted
    return np.asarray(total, dtype=float)


def fit_calibration(actual: np.ndarray, prediction: np.ndarray, method: str) -> CalibrationSpec:
    if method == "none":
        return CalibrationSpec(method="none")
    linear = LinearRegression()
    linear.fit(prediction.reshape(-1, 1), actual)
    return CalibrationSpec(method="linear", coef=float(linear.coef_[0]), intercept=float(linear.intercept_))


def apply_calibration(values: np.ndarray, calibration: CalibrationSpec) -> np.ndarray:
    if calibration.method == "none":
        return np.maximum(values, 0.0)
    adjusted = values * float(calibration.coef) + float(calibration.intercept)
    return np.maximum(adjusted, 0.0)


def run_joint_single_model_forecast(
    feature_store: pd.DataFrame,
    forecast_dates: Sequence[pd.Timestamp],
    revenue_model: ModelArtifacts,
    cogs_model: ModelArtifacts,
    revenue_transform: str,
    cogs_transform: str,
    feature_set: str,
    known_end: pd.Timestamp,
) -> pd.DataFrame:
    history = feature_store[feature_store["Date"] <= known_end].copy()
    known_aux = history.set_index("Date")
    revenue_history = history["Revenue"].astype(float).tolist()
    cogs_history = history["COGS"].astype(float).tolist()

    rows: List[Dict[str, float]] = []
    for date_value in forecast_dates:
        revenue_row = build_prediction_row(date_value, "Revenue", revenue_history, cogs_history, known_aux, known_end, feature_set)
        cogs_row = build_prediction_row(date_value, "COGS", revenue_history, cogs_history, known_aux, known_end, feature_set)

        revenue_frame = pd.DataFrame([revenue_row])[revenue_model.feature_columns]
        cogs_frame = pd.DataFrame([cogs_row])[cogs_model.feature_columns]
        revenue_raw = float(revenue_model.estimator.predict(revenue_frame)[0])
        cogs_raw = float(cogs_model.estimator.predict(cogs_frame)[0])
        revenue_value = inverse_transform_prediction(revenue_raw, revenue_transform, revenue_row["baseline_pred"])
        cogs_value = inverse_transform_prediction(cogs_raw, cogs_transform, cogs_row["baseline_pred"])

        revenue_history.append(revenue_value)
        cogs_history.append(cogs_value)
        rows.append({"Date": date_value, "Revenue": revenue_value, "COGS": cogs_value})

    return pd.DataFrame(rows)


def baseline_seasonal_prediction(train_sales: pd.DataFrame, valid_dates: pd.Series) -> pd.DataFrame:
    history = train_sales.copy()
    history["year"] = history["Date"].dt.year
    history["month"] = history["Date"].dt.month
    history["day"] = history["Date"].dt.day

    annual = history.groupby("year")[["Revenue", "COGS"]].sum()
    full_years = annual.loc[annual.index.min() : annual.index.max()]
    yoy_rev = full_years["Revenue"].pct_change().dropna()
    yoy_cogs = full_years["COGS"].pct_change().dropna()
    growth_rev = float((1 + yoy_rev).prod() ** (1 / max(len(yoy_rev), 1))) if len(yoy_rev) else 1.0
    growth_cogs = float((1 + yoy_cogs).prod() ** (1 / max(len(yoy_cogs), 1))) if len(yoy_cogs) else 1.0

    annual_means = history.groupby("year")[["Revenue", "COGS"]].transform("mean")
    history["rev_norm"] = history["Revenue"] / annual_means["Revenue"]
    history["cogs_norm"] = history["COGS"] / annual_means["COGS"]
    seasonal = history.groupby(["month", "day"])[["rev_norm", "cogs_norm"]].mean().reset_index()

    latest_year = int(history["year"].max())
    base_rev = float(annual.loc[latest_year, "Revenue"] / 365.0)
    base_cogs = float(annual.loc[latest_year, "COGS"] / 365.0)

    future = pd.DataFrame({"Date": valid_dates})
    future["month"] = future["Date"].dt.month
    future["day"] = future["Date"].dt.day
    future["year"] = future["Date"].dt.year
    future["years_ahead"] = future["year"] - latest_year
    future = future.merge(seasonal, on=["month", "day"], how="left")
    future["rev_norm"] = future["rev_norm"].fillna(1.0)
    future["cogs_norm"] = future["cogs_norm"].fillna(1.0)
    future["Revenue"] = base_rev * (growth_rev ** future["years_ahead"]) * future["rev_norm"]
    future["COGS"] = base_cogs * (growth_cogs ** future["years_ahead"]) * future["cogs_norm"]
    return future[["Date", "Revenue", "COGS"]]


def run_backtest(
    feature_store: pd.DataFrame,
    submission_template: pd.DataFrame,
    strategy: str,
    feature_set: str,
    model_names: Sequence[str],
    target_transform: str,
    ensemble: str,
    cv_scheme: str,
    calibration_mode: str,
) -> Dict[str, object]:
    folds = parse_folds(cv_scheme)
    if folds[-1].valid_end > feature_store["Date"].max():
        folds[-1].valid_end = min(folds[-1].valid_end, feature_store["Date"].max())

    residual_model_names = [name for name in model_names if name]
    per_target_fold_predictions = {target: {model_name: [] for model_name in residual_model_names} for target in TARGETS}
    per_target_fold_actuals = {target: [] for target in TARGETS}
    per_target_fold_dates = {target: [] for target in TARGETS}
    per_target_fold_labels = {target: [] for target in TARGETS}
    fold_reports = []
    baseline_fold_reports = []

    for fold in folds:
        train_store = feature_store[feature_store["Date"] <= fold.train_end].copy()
        valid_store = feature_store[(feature_store["Date"] >= fold.valid_start) & (feature_store["Date"] <= fold.valid_end)].copy()
        valid_dates = valid_store["Date"].tolist()
        if train_store.empty or valid_store.empty:
            continue

        baseline_pred = baseline_seasonal_prediction(feature_store[feature_store["Date"] <= fold.train_end][["Date", "Revenue", "COGS"]], valid_store["Date"])
        baseline_metrics = {
            target: compute_metrics(valid_store[target].to_numpy(), baseline_pred[target].to_numpy())
            for target in TARGETS
        }
        baseline_combined = sum(TARGET_WEIGHTS[t] * baseline_metrics[t]["mae"] for t in TARGETS)
        baseline_fold_reports.append({"label": fold.label, "weight": fold.weight, "combined_mae": baseline_combined, "targets": baseline_metrics})

        fold_model_predictions = {
            "Revenue": {model_name: [] for model_name in residual_model_names},
            "COGS": {model_name: [] for model_name in residual_model_names},
        }
        if strategy == "residual":
            trained_models: Dict[str, List[ModelArtifacts]] = {}
            for target in TARGETS:
                train_frame = build_supervised_frame(train_store, target, feature_set, target_transform, cutoff_date=fold.train_end)
                trained_models[target] = train_models(train_frame, residual_model_names)

            for model_name in residual_model_names:
                revenue_artifact = next(item for item in trained_models["Revenue"] if item.name == model_name)
                cogs_artifact = next(item for item in trained_models["COGS"] if item.name == model_name)
                model_forecast = run_joint_single_model_forecast(
                    feature_store=feature_store,
                    forecast_dates=valid_dates,
                    revenue_model=revenue_artifact,
                    cogs_model=cogs_artifact,
                    revenue_transform=target_transform,
                    cogs_transform=target_transform,
                    feature_set=feature_set,
                    known_end=fold.train_end,
                )
                fold_model_predictions["Revenue"][model_name] = model_forecast["Revenue"].tolist()
                fold_model_predictions["COGS"][model_name] = model_forecast["COGS"].tolist()

        fold_report = {"label": fold.label, "weight": fold.weight, "targets": {}}
        for target in TARGETS:
            actual = valid_store[target].to_numpy()
            if strategy == "baseline_only":
                candidate_predictions = {"baseline": baseline_pred[target].to_numpy()}
                chosen_prediction = baseline_pred[target].to_numpy()
                chosen_weights = {"baseline": 1.0}
            else:
                base_preds = {name: np.asarray(fold_model_predictions[target][name], dtype=float) for name in residual_model_names}
                for name in residual_model_names:
                    per_target_fold_predictions[target][name].extend(base_preds[name].tolist())
                candidate_predictions = {"baseline": baseline_pred[target].to_numpy(), **base_preds}
                if ensemble == "none":
                    chosen_prediction = next(iter(base_preds.values()))
                    chosen_weights = {next(iter(base_preds.keys())): 1.0}
                else:
                    chosen_weights = fit_ensemble_weights(candidate_predictions, actual, ensemble)
                    chosen_prediction = apply_ensemble(candidate_predictions, chosen_weights)
            per_target_fold_actuals[target].extend(actual.tolist())
            per_target_fold_dates[target].extend(valid_store["Date"].tolist())
            per_target_fold_labels[target].extend([fold.label] * len(valid_store))
            fold_report["targets"][target] = {
                "baseline": compute_metrics(actual, baseline_pred[target].to_numpy()),
                "selected": compute_metrics(actual, chosen_prediction),
                "selected_weights": chosen_weights,
                "residual_models": {name: compute_metrics(actual, pred) for name, pred in candidate_predictions.items() if name != "baseline"},
            }
            if strategy == "baseline_only":
                per_target_fold_predictions[target]["baseline"] = per_target_fold_predictions[target].get("baseline", [])
        fold_reports.append(fold_report)

    target_reports: Dict[str, object] = {}
    for target in TARGETS:
        actual = np.asarray(per_target_fold_actuals[target], dtype=float)
        fold_labels = np.asarray(per_target_fold_labels[target], dtype=object)
        if strategy == "baseline_only":
            ensemble_weights = {"baseline": 1.0}
            calibration = CalibrationSpec(method="none")
            date_series = pd.to_datetime(per_target_fold_dates[target])
            baseline_segments = []
            for fold in folds:
                fold_store = feature_store[(feature_store["Date"] >= fold.valid_start) & (feature_store["Date"] <= fold.valid_end)]
                if fold_store.empty:
                    continue
                baseline_fold_pred = baseline_seasonal_prediction(
                    feature_store[feature_store["Date"] <= fold.train_end][["Date", "Revenue", "COGS"]],
                    fold_store["Date"],
                )
                baseline_segments.extend(baseline_fold_pred[target].tolist())
            ensemble_prediction = np.asarray(baseline_segments, dtype=float)
            model_metrics = {"baseline": compute_metrics(actual, ensemble_prediction)}
        else:
            base_predictions = {
                name: np.asarray(values, dtype=float)
                for name, values in per_target_fold_predictions[target].items()
            }
            baseline_segments = []
            for fold in folds:
                fold_store = feature_store[(feature_store["Date"] >= fold.valid_start) & (feature_store["Date"] <= fold.valid_end)]
                if fold_store.empty:
                    continue
                baseline_fold_pred = baseline_seasonal_prediction(
                    feature_store[feature_store["Date"] <= fold.train_end][["Date", "Revenue", "COGS"]],
                    fold_store["Date"],
                )
                baseline_segments.extend(baseline_fold_pred[target].tolist())
            candidate_predictions = {"baseline": np.asarray(baseline_segments, dtype=float), **base_predictions}
            if ensemble == "none":
                first_model = residual_model_names[0]
                ensemble_weights = {first_model: 1.0}
                ensemble_prediction = base_predictions[first_model]
            else:
                ensemble_weights = fit_ensemble_weights(candidate_predictions, actual, ensemble)
                ensemble_prediction = apply_ensemble(candidate_predictions, ensemble_weights)
            calibration = CalibrationSpec(method="none")
            model_metrics = {name: compute_metrics(actual, preds) for name, preds in candidate_predictions.items()}

        if calibration_mode in {"linear", "auto"}:
            trial_calibration = fit_calibration(actual, ensemble_prediction, "linear")
            calibrated = apply_calibration(ensemble_prediction, trial_calibration)
            raw_mae = mean_absolute_error(actual, ensemble_prediction)
            calibrated_mae = mean_absolute_error(actual, calibrated)
            if calibration_mode == "linear" or calibrated_mae < raw_mae * 0.998:
                calibration = trial_calibration
                ensemble_prediction = calibrated

        fold_metric_reports = []
        date_series = pd.to_datetime(per_target_fold_dates[target])
        for fold in folds:
            mask = fold_labels == fold.label
            if not mask.any():
                continue
            fold_metric_reports.append(
                {
                    "label": fold.label,
                    "weight": fold.weight,
                    **compute_metrics(actual[mask], ensemble_prediction[mask]),
                }
            )

        weighted_mae = float(sum(item["weight"] * item["mae"] for item in fold_metric_reports))
        monthly_errors = (
            pd.DataFrame({"Date": date_series, "actual": actual, "pred": ensemble_prediction})
            .assign(month=lambda df: df["Date"].dt.to_period("M").astype(str), abs_error=lambda df: np.abs(df["actual"] - df["pred"]))
            .groupby("month")
            .agg(mae=("abs_error", "mean"), actual_mean=("actual", "mean"), pred_mean=("pred", "mean"))
            .reset_index()
        )
        target_reports[target] = {
            "weighted_mae": weighted_mae,
            "ensemble_weights": ensemble_weights,
            "calibration": asdict(calibration),
            "fold_metrics": fold_metric_reports,
            "model_metrics": model_metrics,
            "monthly_error": monthly_errors.to_dict(orient="records"),
            "oof_predictions": ensemble_prediction.tolist(),
            "oof_actuals": actual.tolist(),
            "delta_vs_baseline_weighted_mae": weighted_mae - float(sum(item["weight"] * item["targets"][target]["mae"] for item in baseline_fold_reports)),
            "beats_baseline_latest_fold": (
                fold_metric_reports[-1]["mae"] < baseline_fold_reports[-1]["targets"][target]["mae"]
                if fold_metric_reports and baseline_fold_reports
                else False
            ),
        }

    combined_mae = sum(TARGET_WEIGHTS[target] * target_reports[target]["weighted_mae"] for target in TARGETS)
    baseline_combined_mae = float(sum(item["weight"] * item["combined_mae"] for item in baseline_fold_reports))
    beats_baseline_latest_fold = all(
        target_reports[target]["beats_baseline_latest_fold"] for target in TARGETS
    )

    return {
        "config": {
            "strategy": strategy,
            "feature_set": feature_set,
            "models": list(residual_model_names),
            "target_transform": target_transform,
            "ensemble": ensemble,
            "cv_scheme": cv_scheme,
            "calibration_mode": calibration_mode,
            "forecast_horizon_start": str(submission_template["Date"].min().date()),
            "forecast_horizon_end": str(submission_template["Date"].max().date()),
        },
        "combined_weighted_mae": combined_mae,
        "baseline_combined_weighted_mae": baseline_combined_mae,
        "delta_vs_baseline_combined_mae": combined_mae - baseline_combined_mae,
        "beats_baseline_latest_fold": beats_baseline_latest_fold,
        "targets": target_reports,
        "baseline_fold_reports": baseline_fold_reports,
        "fold_reports": fold_reports,
    }


def fit_target_full(
    feature_store: pd.DataFrame,
    target: str,
    strategy: str,
    feature_set: str,
    transform: str,
    model_names: Sequence[str],
    ensemble: str,
    calibration: CalibrationSpec,
    ensemble_weights: Dict[str, float],
) -> TargetRunArtifacts:
    train_frame = build_supervised_frame(feature_store, target, feature_set, transform)
    models = train_models(train_frame, model_names)
    return TargetRunArtifacts(
        target=target,
        strategy=strategy,
        transform=transform,
        feature_set=feature_set,
        model_names=list(model_names),
        ensemble=ensemble,
        ensemble_weights=ensemble_weights,
        models=models,
        calibration=calibration,
        training_rows=len(train_frame),
        feature_columns=models[0].feature_columns if models else [],
    )


def run_ablation_suite(
    feature_store: pd.DataFrame,
    submission_template: pd.DataFrame,
    model_names: Sequence[str],
    target_transform: str,
    ensemble: str,
    cv_scheme: str,
    calibration_mode: str,
) -> Dict[str, object]:
    configs = [
        ("baseline_only", "baseline", ["lgbm"], "none"),
        ("residual_target_only", "target_only", ["lgbm"], "none"),
        ("residual_commerce", "commerce", ["lgbm"], "none"),
        ("residual_commerce_inventory", "commerce_inventory", ["lgbm"], "none"),
        ("residual_weighted_ensemble", "commerce_inventory", list(model_names), ensemble),
    ]
    results = {}
    for label, feature_set, cfg_models, cfg_ensemble in configs:
        result = run_backtest(
            feature_store=feature_store,
            submission_template=submission_template,
            strategy="baseline_only" if label == "baseline_only" else "residual",
            feature_set=feature_set,
            model_names=cfg_models,
            target_transform=target_transform,
            ensemble=cfg_ensemble,
            cv_scheme=cv_scheme,
            calibration_mode=calibration_mode,
        )
        results[label] = {
            "feature_set": feature_set,
            "combined_weighted_mae": result["combined_weighted_mae"],
            "baseline_combined_weighted_mae": result["baseline_combined_weighted_mae"],
            "delta_vs_baseline_combined_mae": result["delta_vs_baseline_combined_mae"],
            "beats_baseline_latest_fold": result["beats_baseline_latest_fold"],
            "targets": {
                target: {
                    "weighted_mae": result["targets"][target]["weighted_mae"],
                    "delta_vs_baseline_weighted_mae": result["targets"][target]["delta_vs_baseline_weighted_mae"],
                    "model_metrics": result["targets"][target]["model_metrics"],
                }
                for target in TARGETS
            },
        }
    return results


def fit_and_submit(
    feature_store: pd.DataFrame,
    submission_template: pd.DataFrame,
    backtest_report: Dict[str, object],
    strategy: str,
    feature_set: str,
    model_names: Sequence[str],
    target_transform: str,
    ensemble: str,
) -> pd.DataFrame:
    if strategy == "baseline_only":
        submission = baseline_seasonal_prediction(feature_store[["Date", "Revenue", "COGS"]], submission_template["Date"])
        return submission_template[["Date"]].merge(submission, on="Date", how="left")

    target_artifacts: Dict[str, TargetRunArtifacts] = {}
    for target in TARGETS:
        target_artifacts[target] = fit_target_full(
            feature_store=feature_store,
            target=target,
            strategy=strategy,
            feature_set=feature_set,
            transform=target_transform,
            model_names=model_names,
            ensemble=ensemble,
            calibration=CalibrationSpec(**backtest_report["targets"][target]["calibration"]),
            ensemble_weights=backtest_report["targets"][target]["ensemble_weights"],
        )

    per_model_forecasts = {
        "baseline": baseline_seasonal_prediction(feature_store[["Date", "Revenue", "COGS"]], submission_template["Date"])
    }
    for model_name in model_names:
        revenue_model = next(item for item in target_artifacts["Revenue"].models if item.name == model_name)
        cogs_model = next(item for item in target_artifacts["COGS"].models if item.name == model_name)
        per_model_forecasts[model_name] = run_joint_single_model_forecast(
            feature_store=feature_store,
            forecast_dates=submission_template["Date"].tolist(),
            revenue_model=revenue_model,
            cogs_model=cogs_model,
            revenue_transform=target_artifacts["Revenue"].transform,
            cogs_transform=target_artifacts["COGS"].transform,
            feature_set=feature_set,
            known_end=feature_store["Date"].max(),
        )

    revenue_matrix = {name: frame["Revenue"].to_numpy() for name, frame in per_model_forecasts.items()}
    cogs_matrix = {name: frame["COGS"].to_numpy() for name, frame in per_model_forecasts.items()}
    if ensemble == "none":
        first_model = model_names[0]
        revenue_base = revenue_matrix[first_model]
        cogs_base = cogs_matrix[first_model]
    else:
        revenue_base = apply_ensemble(revenue_matrix, target_artifacts["Revenue"].ensemble_weights)
        cogs_base = apply_ensemble(cogs_matrix, target_artifacts["COGS"].ensemble_weights)
    revenue_forecast = apply_calibration(
        revenue_base,
        target_artifacts["Revenue"].calibration,
    )
    cogs_forecast = apply_calibration(
        cogs_base,
        target_artifacts["COGS"].calibration,
    )
    submission = submission_template.copy()
    submission["Revenue"] = revenue_forecast
    submission["COGS"] = cogs_forecast
    return submission


def write_notebook_hint() -> None:
    if not NOTEBOOK_PATH.exists():
        return
    print(f"Notebook available for analysis: {NOTEBOOK_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecasting pipeline with feature store, leaderboard CV, and model ensembling.")
    parser.add_argument("--mode", choices=["backtest", "submit"], default="submit")
    parser.add_argument("--strategy", choices=STRATEGIES, default="residual")
    parser.add_argument("--feature-set", choices=FEATURE_SETS, default="commerce_inventory")
    parser.add_argument("--models", default="lgbm")
    parser.add_argument("--target-transform", choices=TARGET_TRANSFORMS, default="residual")
    parser.add_argument("--cv-scheme", choices=CV_SCHEMES, default="leaderboard")
    parser.add_argument("--ensemble", choices=ENSEMBLES, default="weighted")
    parser.add_argument("--calibration", choices=CALIBRATIONS, default="auto")
    parser.add_argument("--ablation", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all_data()
    feature_store = build_daily_feature_store(data)
    feature_store.to_csv(FEATURE_STORE_PATH, index=False)

    model_names = [item.strip() for item in args.models.split(",") if item.strip()]
    backtest_report = run_backtest(
        feature_store=feature_store,
        submission_template=data["submission"],
        strategy=args.strategy,
        feature_set=args.feature_set,
        model_names=model_names,
        target_transform=args.target_transform,
        ensemble=args.ensemble,
        cv_scheme=args.cv_scheme,
        calibration_mode=args.calibration,
    )
    if args.ablation:
        backtest_report["ablation"] = run_ablation_suite(
            feature_store=feature_store,
            submission_template=data["submission"],
            model_names=model_names,
            target_transform=args.target_transform,
            ensemble=args.ensemble,
            cv_scheme=args.cv_scheme,
            calibration_mode=args.calibration,
        )

    with METRICS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(backtest_report, handle, ensure_ascii=False, indent=2)

    comparison_payload = {
        f"{args.strategy}:{args.feature_set}": {
            "combined_weighted_mae": backtest_report["combined_weighted_mae"],
            "baseline_combined_weighted_mae": backtest_report["baseline_combined_weighted_mae"],
            "delta_vs_baseline_combined_mae": backtest_report["delta_vs_baseline_combined_mae"],
            "beats_baseline_latest_fold": backtest_report["beats_baseline_latest_fold"],
            "targets": {
                target: {
                    "weighted_mae": backtest_report["targets"][target]["weighted_mae"],
                    "delta_vs_baseline_weighted_mae": backtest_report["targets"][target]["delta_vs_baseline_weighted_mae"],
                    "ensemble_weights": backtest_report["targets"][target]["ensemble_weights"],
                    "model_metrics": backtest_report["targets"][target]["model_metrics"],
                }
                for target in TARGETS
            },
        }
    }
    if "ablation" in backtest_report:
        comparison_payload["ablation"] = backtest_report["ablation"]
    with MODEL_COMPARISON_PATH.open("w", encoding="utf-8") as handle:
        json.dump(comparison_payload, handle, ensure_ascii=False, indent=2)

    print(f"Combined weighted MAE: {backtest_report['combined_weighted_mae']:,.2f}")
    print(f"Baseline combined weighted MAE: {backtest_report['baseline_combined_weighted_mae']:,.2f}")
    print(f"Delta vs baseline: {backtest_report['delta_vs_baseline_combined_mae']:,.2f}")
    print(f"Beats baseline on latest fold: {backtest_report['beats_baseline_latest_fold']}")

    if args.mode == "submit":
        submission = fit_and_submit(
            feature_store=feature_store,
            submission_template=data["submission"],
            backtest_report=backtest_report,
            strategy=args.strategy,
            feature_set=args.feature_set,
            model_names=model_names,
            target_transform=args.target_transform,
            ensemble=args.ensemble,
        )
        submission.to_csv(SUBMISSION_PATH, index=False)
        print(f"Saved submission to: {SUBMISSION_PATH}")

    print(f"Saved metrics to: {METRICS_PATH}")
    print(f"Saved model comparison to: {MODEL_COMPARISON_PATH}")
    print(f"Saved feature store to: {FEATURE_STORE_PATH}")
    write_notebook_hint()


if __name__ == "__main__":
    main()
