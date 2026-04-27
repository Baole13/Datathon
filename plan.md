1. Nhận định bài toán

Đây không nên làm như bài regression thường. Phải coi là forecasting theo thời gian, vì test nằm sau train. Điểm mạnh sẽ đến từ:

Lag features: doanh thu hôm qua, 7 ngày trước, 14 ngày, 28 ngày, 365 ngày, 730 ngày.
Rolling features: trung bình 7/14/28/56/365 ngày, rolling std, rolling median.
Calendar features: thứ trong tuần, tháng, quý, cuối tuần, đầu/cuối tháng, dịp Tết/holiday nội bộ nếu tự suy ra từ lịch trong dữ liệu, không lấy dữ liệu ngoài.
Business features từ các bảng khác: traffic, promotion, inventory, return/refund, order status, payment, shipment.
Recursive forecasting: vì test kéo dài 18 tháng, các lag trong test phải được cập nhật bằng chính dự báo trước đó, không fill sai bằng median.

Maxio chia revenue forecasting thành nhiều hướng như historical performance, moving average, regression, bottom-up và scenario analysis. Với đề này, hướng phù hợp nhất là hybrid: dùng historical/moving-average làm baseline, regression/ML để học nhiều biến tác động, và bottom-up từ traffic–orders–inventory–promotion để tăng sức mạnh mô hình.

2. Baseline bắt buộc phải có

Trước khi ML/DL, nên xây baseline để biết mô hình có thật sự tốt không:

Baseline	Ý nghĩa
Naive lag 7	Doanh thu ngày này = doanh thu cùng thứ tuần trước
Seasonal lag 365	Doanh thu ngày này = cùng ngày năm trước
Moving average 28 ngày	Làm mượt biến động ngắn hạn
0.5 × lag365 + 0.5 × rolling28	Baseline mạnh cho dữ liệu có mùa vụ

Trong report, baseline rất quan trọng vì chứng minh mô hình ML có cải thiện thật, không chỉ chạy thuật toán.

3. Feature engineering nên làm
Nhóm A — Time-series features

Tạo từ sales.csv:

lag_1, lag_7, lag_14, lag_28, lag_56, lag_365, lag_730
rolling_mean_7, rolling_mean_14, rolling_mean_28, rolling_mean_56
rolling_std_7, rolling_std_28
rolling_median_28
ewm_7, ewm_28
revenue_growth_7 = revenue / lag_7 - 1
revenue_growth_365 = revenue / lag_365 - 1

Đặc biệt nên có lag_365 và lag_730 vì train dài hơn 10 năm, test nằm 2023–2024 nên mùa vụ năm trước rất hữu ích.

Nhóm B — Calendar features
dayofweek
is_weekend
day
month
quarter
year
weekofyear
is_month_start
is_month_end
is_quarter_start
is_quarter_end
days_from_start
sin/cos dayofyear
sin/cos month

Dùng sin/cos để mô hình hiểu tính chu kỳ:

df["sin_doy"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
df["cos_doy"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
Nhóm C — Web traffic features

Từ web_traffic.csv có thể aggregate theo ngày:

total_sessions
total_unique_visitors
total_page_views
avg_bounce_rate
avg_session_duration
traffic_source_mix: organic, paid, email, social
conversion_proxy = revenue / sessions

Không dùng conversion_proxy trực tiếp cho test nếu cần Revenue để tính. Nhưng dùng lag của conversion proxy trong train thì được.

Nhóm D — Promotion features

Từ promotions.csv + order_items.csv:

promo_active_count
promo_percentage_count
promo_fixed_count
avg_discount_rate
total_discount_amount
promo_channel_count
stackable_promo_count
is_big_campaign_day

Promotion thường làm tăng revenue nhưng cũng có thể giảm margin. Trong report nên giải thích: mô hình học được khuyến mãi tác động mạnh đến demand spike.

Nhóm E — Inventory features

Từ inventory.csv aggregate theo tháng rồi merge về ngày:

stock_on_hand_sum
units_received_sum
units_sold_sum
stockout_days_sum
fill_rate_mean
stockout_flag_mean
overstock_flag_mean
reorder_flag_mean
sell_through_rate_mean

Inventory quan trọng vì doanh thu có thể thấp không phải do demand thấp mà do stockout.

Nhóm F — Transaction features

Từ orders, order_items, payments, returns, shipments:

num_orders
num_customers
avg_order_value
total_quantity
discount_amount_sum
return_quantity_sum
refund_amount_sum
cancelled_order_count
delivered_order_count
payment_method_mix
device_type_mix
order_source_mix
shipping_fee_sum
avg_delivery_delay

Lưu ý: Với test, nếu các bảng transaction chỉ có train-period thì chỉ dùng lag/rolling. Nếu có future transaction đến 2024 thì cần kiểm tra leakage: nếu thông tin phát sinh sau ngày dự báo thì không được dùng.

4. Mô hình nên thử
Mô hình chính nên dùng
Model	Vai trò
LightGBM	Rất mạnh cho tabular time-series
CatBoost	Tốt với categorical features
XGBoost	Baseline boosting mạnh
Random Forest / ExtraTrees	Tham khảo, thường kém hơn boosting
SARIMAX / Prophet-like decomposition	Baseline thống kê, giải thích mùa vụ
LSTM/GRU/TCN	Chỉ nên dùng nếu có đủ thời gian, thường khó thắng LightGBM với dữ liệu tabular

Khuyến nghị thực tế: LightGBM + CatBoost + XGBoost ensemble.

5. Chiến lược validation đúng

Không được chia random. Phải dùng walk-forward validation:

Fold 1: Train 2012–2018 → Valid 2019
Fold 2: Train 2012–2019 → Valid 2020
Fold 3: Train 2012–2020 → Valid 2021
Fold 4: Train 2012–2021 → Valid 2022

Hoặc validation cuối:

Train: 2012–2021
Valid: 2022
Test: 2023–2024

Vì test là tương lai, validation 2022 phản ánh đúng tình huống Kaggle.

6. Target transform

Nên thử:

y_train = np.log1p(Revenue)
prediction = np.expm1(model.predict(X_test))

Lý do: revenue thường lệch phải, có spike lớn. log1p giúp giảm RMSE vì RMSE phạt mạnh các lỗi lớn.

7. Recursive forecasting là điểm then chốt

Vì test dài từ 2023 đến 2024, nếu tạo lag_7, lag_28, lag_365 cho test mà không cập nhật bằng prediction thì feature sẽ bị NaN hoặc sai. Cách đúng:

Dự báo 2023-01-01
→ thêm prediction này vào lịch sử
→ dùng nó để tạo lag cho 2023-01-02, 2023-01-08...
→ tiếp tục đến 2024-07-01

Đây là phần dễ giúp tăng điểm mạnh hơn nhiều đội.

8. Ensemble đề xuất

Công thức đơn giản nhưng hiệu quả:

final_pred =
0.45 * LightGBM
+ 0.30 * CatBoost
+ 0.15 * XGBoost
+ 0.10 * SeasonalBaseline

Có thể tối ưu weight theo validation MAE:

weight_i ∝ 1 / MAE_i
9. Cách tối ưu theo 3 metric
Metric	Cách tối ưu
MAE	Dùng objective MAE/L1, median features, loại outlier nhẹ
RMSE	Dùng log1p target, xử lý spike, ensemble
R²	Bắt trend + seasonality tốt, không để model underfit

Nếu leaderboard dùng cả 3, không nên chỉ tối ưu MAE. Nên chọn model có MAE thấp nhưng RMSE không quá cao, vì RMSE cao nghĩa là model dự báo sai nặng ở các ngày spike.

10. Pipeline mạnh nên triển khai
1. Load data
2. Parse date
3. Aggregate tất cả bảng về daily level
4. Merge vào sales daily
5. Tạo calendar features
6. Tạo lag/rolling features
7. Walk-forward validation
8. Train LightGBM/CatBoost/XGBoost
9. Recursive predict test
10. Ensemble
11. Post-processing: Revenue >= 0
12. Export submission.csv giữ đúng thứ tự sample_submission
13. SHAP/feature importance cho report
11. Điểm cần viết trong report để ăn 8 điểm kỹ thuật

Report nên có mục:

Forecasting methodology:
- Vì đây là bài toán time-series nên dùng walk-forward validation, không random split.
- Feature được chia thành calendar, lag/rolling, traffic, promotion, inventory, transaction.
- Dùng recursive prediction để tránh lỗi lag trong test.
- Dùng log1p target để giảm ảnh hưởng ngày doanh thu bất thường.
- Ensemble nhiều mô hình boosting để giảm variance.
- SHAP cho thấy revenue bị ảnh hưởng bởi lag_7, lag_365, rolling_28, sessions, promotion, stockout.
Kết luận chiến lược

Mô hình nên theo hướng:

LightGBM/CatBoost tabular forecasting + lag/rolling/time features + business features + recursive prediction + ensemble + SHAP.

Đây là hướng thực dụng nhất để tối ưu MAE/RMSE/R², đồng thời phù hợp rubric vì vừa có hiệu suất, vừa giải thích được yếu tố kinh doanh như mùa vụ, traffic, promotion, tồn kho và hành vi khách hàng.