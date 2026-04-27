Dưới đây là **kế hoạch triển khai hoàn chỉnh (production-level)** cho phần 3 – *Sales Forecasting*, được thiết kế để tối ưu cả **điểm Kaggle + điểm báo cáo kỹ thuật**. Kế hoạch này bám sát yêu cầu đề bài và tối đa hóa khả năng đạt **top leaderboard**.

---

# 🚀 I. Tổng quan chiến lược

### Mục tiêu

* Dự báo `Revenue` theo ngày (2023–2024)
* Tối ưu: **MAE ↓, RMSE ↓, R² ↑**
* Đảm bảo:

  * ❌ Không leakage
  * ✅ Walk-forward validation
  * ✅ Explainability (SHAP)

---

# 🧠 II. Kiến trúc pipeline (chuẩn thi)

```text
RAW DATA
   ↓
Data Cleaning & Aggregation (daily level)
   ↓
Feature Engineering
   ↓
Train / Validation (time-based split)
   ↓
Model Training (LightGBM / CatBoost / XGBoost)
   ↓
Recursive Forecasting (test)
   ↓
Ensemble
   ↓
Submission.csv
   ↓
Explainability (SHAP)
```

---

# ⚙️ III. Kế hoạch triển khai chi tiết (step-by-step)

## 🔹 Phase 1 — Data Engineering (1–2 ngày)

### 1. Load & chuẩn hóa dữ liệu

* Parse toàn bộ `date` về datetime
* Sort theo thời gian
* Đảm bảo không missing date (fill gap nếu cần)

---

### 2. Aggregate về **daily-level**

👉 Vì target là daily revenue → tất cả bảng phải join về **Date**

#### Tạo bảng master:

```text
df_main (Date-level)
= sales.csv
+ web_traffic (groupby date)
+ orders (groupby date)
+ order_items (groupby date)
+ payments (groupby date)
+ returns (groupby date)
+ shipments (groupby date)
+ inventory (monthly → forward fill daily)
```

---

## 🔹 Phase 2 — Feature Engineering (2–3 ngày)

### 1. Time-series features (CORE)

```text
lag_1, lag_7, lag_14, lag_28, lag_56, lag_365, lag_730
rolling_mean_7, 14, 28, 56
rolling_std_7, 28
rolling_median_28
ewm_7, ewm_28
```

👉 **BẮT BUỘC phải có:**

* lag_7 (weekly pattern)
* lag_28 (monthly)
* lag_365 (yearly seasonality)

---

### 2. Calendar features

```text
dayofweek
is_weekend
day
month
quarter
weekofyear
is_month_start/end
sin/cos dayofyear
```

---

### 3. Business features (điểm ăn tiền)

#### 🔥 Web traffic

```text
sessions
unique_visitors
page_views
bounce_rate
avg_session_duration
traffic_source_ratio
```

---

#### 🔥 Promotion

```text
num_active_promos
avg_discount
total_discount
promo_type_count
```

---

#### 🔥 Inventory

```text
stock_on_hand
stockout_days
fill_rate
stockout_flag
sell_through_rate
```

👉 Feature này giúp model hiểu:

> "Revenue thấp vì hết hàng, không phải vì demand thấp"

---

#### 🔥 Transaction

```text
num_orders
num_customers
avg_order_value
total_quantity
refund_amount
return_rate
payment_method_distribution
```

---

## 🔹 Phase 3 — Validation Strategy (CỰC KỲ QUAN TRỌNG)

### ❌ Sai (bị trừ điểm)

* Random split

### ✅ Đúng

```text
Train: 2012–2021
Valid: 2022
Test: 2023–2024
```

Hoặc:

```text
Walk-forward:
Fold1: → 2019
Fold2: → 2020
Fold3: → 2021
Fold4: → 2022
```

---

## 🔹 Phase 4 — Modeling (2–3 ngày)

### 1. Model chính

```text
LightGBM (main)
CatBoost (support)
XGBoost (support)
```

---

### 2. Target transform

```python
y = log1p(Revenue)
pred = expm1(pred)
```

👉 Giảm RMSE rất mạnh

---

### 3. Hyperparameter tuning

Dùng Optuna:

```text
num_leaves
max_depth
learning_rate
n_estimators
min_data_in_leaf
feature_fraction
```

---

## 🔹 Phase 5 — Recursive Forecasting (KEY WIN)

### ❗ Vấn đề

* Test không có lag features

### ✅ Giải pháp

```text
predict 2023-01-01
→ append vào history
→ predict 2023-01-02
→ ...
→ đến 2024-07-01
```

👉 Đây là điểm mà 80% team làm sai

---

## 🔹 Phase 6 — Ensemble (1 ngày)

```text
final_pred =
0.45 * LightGBM
+ 0.30 * CatBoost
+ 0.15 * XGBoost
+ 0.10 * Seasonal baseline
```

---

## 🔹 Phase 7 — Evaluation

Tính trên validation:

```text
MAE
RMSE
R²
```

---

## 🔹 Phase 8 — Explainability (SHAP)

Bắt buộc cho report:

```python
shap.summary_plot(...)
```

### Expected insight:

```text
Top features:
- lag_7
- lag_365
- rolling_mean_28
- sessions
- promotions
- stockout_flag
```

---

# 📊 IV. Timeline đề xuất (chuẩn thi)

| Ngày    | Task                        |
| ------- | --------------------------- |
| Day 1–2 | Data cleaning + aggregation |
| Day 3–4 | Feature engineering         |
| Day 5   | Baseline + validation       |
| Day 6–7 | Model training              |
| Day 8   | Recursive forecasting       |
| Day 9   | Ensemble + tuning           |
| Day 10  | SHAP + report               |

---

# 🎯 V. Checklist để đạt điểm cao

### ✅ Performance (12đ)

* Lag + rolling đúng
* Recursive forecasting
* Ensemble

---

### ✅ Technical report (8đ)

* Walk-forward validation
* No leakage
* SHAP explainability
* Feature engineering rõ ràng

---

# 💡 VI. Chiến lược nâng cấp (nếu muốn top leaderboard)

1. Weighted ensemble theo MAE:

```text
weight_i ∝ 1 / MAE_i
```

2. Add feature:

```text
trend = rolling_mean_365
seasonal_ratio = revenue / lag_365
```

3. Outlier smoothing:

```text
Revenue = clip(percentile 1–99)
```

4. Multi-model stacking:

* Level 1: LightGBM, CatBoost
* Level 2: Linear regression

---

# 🧩 Kết luận

Pipeline tối ưu nhất:

```text
Time-series + Business features
+ LightGBM/CatBoost
+ Recursive forecasting
+ Ensemble
+ SHAP explainability
```


