# Bằng chứng cho báo cáo cuối kỳ (Phase 2)

Mỗi dòng: nhận định → tệp chứng minh → loại bằng chứng. Trạng thái:
**✅ đã hiện thực và kiểm chứng bằng chạy thật** · **🟡 hiện thực, kiểm chứng một phần** · **⏸ hoãn**.
Loại bằng chứng: *thí nghiệm* (chạy thật trên dữ liệu đầy đủ), *tích hợp* (nhiều thành phần chạy cùng
nhau), *unit test*, *smoke test*.

## 1. Trạng thái thành phần

| Thành phần | Trạng thái | Bằng chứng |
|---|---|---|
| Sửa navigation Streamlit (trang Real-time + Model management) | ✅ | `reports/phase2/streamlit_apptest.json` (30/11: AppTest qua entry point thật, 6 trang, 0 exception; hiển thị deployed `catboost v2`, champion v2); `tests/test_phase2.py` |
| Bỏ ngưỡng hard-code, đọc ngưỡng từ metadata model | ✅ | `app/pages/4_realtime_pipeline.py` → `model_catalog.threshold_for`; unit test |
| Phân biệt Sepsyd / reference_baseline_v1 / MLflow champion | ✅ | sidebar + trang Real-time (AppTest) |
| Split Phase 2 tất định, giữ nguyên holdout_v1 | ✅ | `src/phase2/splits.py`; unit test so khớp holdout_v1 |
| Preprocessor fit chỉ trên train; Gold `features_p2` trên HDFS | ✅ thí nghiệm | `reports/phase2/gold_p2_build.json` |
| Snapshot huấn luyện xuất phát từ HDFS Gold | ✅ thí nghiệm | `gold_p2_build.json` → `snapshot.source_gold_path = hdfs://…/gold/features_p2` |
| 6 thuật toán huấn luyện + đánh giá | ✅ thí nghiệm | `reports/phase2/model_comparison.{csv,json}`, `training_summary.json`, MLflow |
| MLflow Tracking | ✅ | experiment `sepsis_multimodel_training` (http://localhost:5000) |
| Chọn champion + Model Registry + alias | ✅ | `reports/phase2/champion_selection.json`; registry `sepsis_prediction_model` |
| Đánh giá hold-out một lần, sau khi chọn | ✅ thí nghiệm | `reports/phase2/holdout_evaluation.json` |
| Hợp đồng phục vụ chung cho 6 thuật toán | ✅ | `deployment_compatibility.json` (image Spark), kiểm tra trong image Airflow; unit test |
| Suy luận batch phân tán bằng champion | ✅ thí nghiệm | `batch_inference_champion_v1.json` (XGBoost v1), `batch_inference_champion_v2.json` (CatBoost v2) |
| Streaming dùng champion ghim version | ✅ tích hợp | `p2_stream_cluster.json`, `artifacts/phase2/deployed_model.json` (local) |
| Streaming = batch | ✅ tích hợp | `p2_stream_vs_batch.json` (9.429/9.429 trùng từng bit) |
| Replay lịch sử, nhập viện so le, đồng hồ mô phỏng | ✅ tích hợp | `logs/phase2_producer.log`; unit test `test_replay_schedule_*` |
| Nhãn trễ qua `icu.outcomes` + ledger kiểm định | ✅ tích hợp | ledger 250/250; chạy lại đọc 0 (idempotent); unit test cổng nhãn |
| Retraining tự động bằng Airflow (chạy thật) | ✅ tích hợp | `reports/phase2/retraining_summary.json` (cycle1), log `airflow dags test` |
| Champion–challenger + promotion | ✅ | cycle1: CatBoost v2 được promote (chính sách định trước) |
| Bỏ qua khi thiếu dữ liệu mới | ✅ | cycle2: `skipped`; `retraining_summary.json` → `cycles[cycle2].attempts` (0 rồi 40 bệnh nhân mới, đều < 200) |
| Rollback | ✅ | `reports/phase2/rollback_drill.json` |
| Triển khai champion mới vào streaming (khởi động lại có kiểm soát) | ✅ tích hợp | `p2_stream_cluster_v2.json` (ghim `catboost-v2`) |
| **Demo cuối trên cụm (30/11), chờ `READY` rồi mới phát** | ✅ tích hợp | `final_stabilization.json`, `p2_final_demo.json`, `p2_final_demo_vs_batch.json`: 1.464 sự kiện → 1.436 giờ (loại 28 bản trùng), 1.436/1.436 trùng từng bit với batch, 31 cảnh báo = +31 offset `sepsis.alerts` |
| Airflow bỏ qua khi thiếu dữ liệu, có ghi bằng chứng | ✅ tích hợp | `retraining_summary.json` → `cycles[cycle2].attempts[-1].trigger = "airflow"` (40 < 200) |
| Định danh model tất định (`bundle_sha256`) | ✅ unit test | `SepsisModel.content_sha256` — hash tên + nội dung file; v2 = `a3fa6414…` ở cả `deployed_model.json` và báo cáo streaming |
| Benchmark tài nguyên | 🟡 2/3 cấu hình | `reports/phase2/resource_benchmark.json` (1 core 321,9 s; 2 core 230,6 s = 1,40×; 4 core không hoàn tất — executor bị mất do thiếu RAM) |
| Prometheus/Grafana, drift, CI/CD mở rộng, Lakehouse | ngoài phạm vi | quyết định phạm vi cuối; `FINAL_LIMITATIONS.md` mục 6 |

## 2. Huấn luyện và chọn champion (cycle0)

* Snapshot `cycle0`: train 5.000 bệnh nhân / 193.972 giờ / 3.657 giờ dương tính; calibration 3.027 /
  115.652; promotion 3.026 / 114.798; holdout 8.067 / 313.783 (`gold_p2_build.json`).
* Bảng 6 model: `model_comparison.csv`. Champion: **XGBoost**, registry **v1**, ngưỡng 0,40, AUPRC
  promotion 0,0969 (`champion_selection.json`).
* Hold-out (một lần): XGBoost v1 AUPRC 0,1080 / AUROC 0,8124 / Utility 0,3600; Phase 1 baseline
  0,1149 / 0,8286 / 0,3926 (`holdout_evaluation.json`).
* Lỗi phát hiện & sửa trong quá trình: `defects_found.json` (LightGBM early stopping; URI artifact MLflow
  trên Windows; emoji/cp1252; `spark.jars.packages` cần winutils; CatBoost `set_params`).

## 3. Retraining (cycle1, chạy bằng Airflow 3.2.2 `dags test`)

* Snapshot `cycle1` = train `cycle0` (5.000 bệnh nhân) + **250 bệnh nhân replay_w1** có nhãn trễ
  (9.429 giờ, 229 giờ dương tính) → 5.250 bệnh nhân / 203.401 giờ. Đặc trưng từ HDFS Gold, nhãn từ
  ledger `icu.outcomes`.
* Cả 6 thuật toán được huấn luyện lại. So sánh trên cùng cohort promotion:

| Vai trò | Thuật toán | AUPRC | Utility |
|---|---|---:|---:|
| champion trước (v1) | XGBoost | 0,0969 | 0,3453 |
| **ứng viên tốt nhất → promote (v2)** | **CatBoost** | **0,1002** | 0,3439 |
| ứng viên | XGBoost | 0,0907 | 0,3166 |
| ứng viên | Random Forest | 0,0810 | 0,3129 |
| ứng viên | LightGBM | 0,0797 | 0,2922 |
| ứng viên | Logistic Regression | 0,0758 | 0,2857 |
| ứng viên | Decision Tree | 0,0638 | 0,2586 |

* Quyết định: **promote CatBoost v2** — AUPRC +0,00323 (yêu cầu ≥ 0,002), Utility giảm 0,00140 (cho
  phép ≤ 0,01). `previous_champion` = v1. Lưu ý: mức tăng nhỏ, trên một cohort 3.026 bệnh nhân, một
  lần chạy — không kết luận CatBoost "tốt hơn" một cách thống kê.
* `cycle2` chạy ngay sau đó: **bỏ qua** (0 bệnh nhân mới < 200). Sau khi replay thêm 40 bệnh nhân
  `replay_w2`, chạy lại vẫn **bỏ qua** (40 < 200). Cổng điều kiện là một hàm dùng chung
  (`src/phase2/retraining.py::eligibility`); mọi lần bỏ qua được ghi vào `cycles[cycle2].attempts` mà
  không ghi đè lần trước: 0 bệnh nhân (`trigger` chưa có trường này), 40 (`manual-verification`, gọi
  hàm trên host khi Docker tắt), 40 (`airflow`, `airflow dags test` ngày 30/11).

## 4. Hiệu năng và khả năng mở rộng

* Phase 1 (giữ nguyên): `reports/bigdata/benchmark_summary.md`, hình `reports/phase2/figures/p1_pandas_vs_spark_scalability.png`.
* Phase 2 — Gold `features_p2` 1.552.210 dòng: 398,8 s trên cụm (executor 1 GB).
* Batch inference champion (308.792 dòng): XGBoost v1 44,3 s; CatBoost v2 35,2 s.
* Benchmark tài nguyên (cùng khối lượng 1x, 1.552.210 dòng, executor 1 GB): 1 executor × 1 core **321,9 s** (4.823 dòng/s); 1 executor × 2 core **230,6 s** (6.732 dòng/s, tăng tốc 1,40×); 2 executor × 2 core **không hoàn tất** — executor liên tục bị mất (ExecutorLostFailure, phù hợp với bị kill do hết bộ nhớ) khi host chỉ còn ~1,4 GiB trống; không có số đo. Cùng số dòng đầu ra ở 2 cấu hình hoàn tất. Một máy vật lý.

## 5. Kiểm thử

`reports/phase2/integration_test_summary.json` — tách bạch unit test (pytest), test tích hợp và các thí
nghiệm chạy thật. Bộ test cuối (30/11/2026, host): **193 passed, 3 skipped** (3 test DAG cần Airflow SDK,
không có trên Windows; DAG được kiểm chứng bằng `airflow dags test` thật).

## 6. Hình cho báo cáo (`reports/phase2/figures/`, sinh từ dữ liệu đo)

`p2_val_AUPRC.png`, `p2_val_AUROC.png`, `p2_val_Utility.png`, `p2_precision_recall_f1.png`
(đánh giá trên cohort promotion), `p2_train_seconds.png` (fit trên snapshot train 5.000 bệnh nhân),
`p2_retraining_cycle1.png`, `p1_pandas_vs_spark_scalability.png` (Phase 1, 10/2026),
`p2_resource_scaling.png` (Phase 2, 11/2026); kiến trúc: `docs/figures/architecture_phase2.png`.
Mỗi hình ghi phase, workload, cohort và cấu hình trên tiêu đề; `figures/INDEX.json` lưu cùng metadata.
Hai thí nghiệm mở rộng Phase 1 và tài nguyên Phase 2 **không so sánh trực tiếp** (khác thời điểm, bộ nhớ
executor, tải nền).
