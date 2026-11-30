# Báo cáo hiện thực Phase 2 — Big Data & MLOps cho hệ thống cảnh báo sớm nhiễm khuẩn huyết

> Viết để chuyển thẳng vào báo cáo cuối kỳ. Mọi con số đọc từ tệp trong `reports/phase2/` hoặc
> `reports/bigdata/`; bảng truy vết ở [`FINAL_REPORT_EVIDENCE.md`](FINAL_REPORT_EVIDENCE.md).
> Nguyên mẫu nghiên cứu — **không phải công cụ chẩn đoán lâm sàng.**

## 1. Bài toán và mục tiêu

Nhiễm khuẩn huyết (sepsis) cần được phát hiện sớm. Đề tài xây dựng một hệ thống Big Data nhận dữ
liệu sinh hiệu/xét nghiệm theo giờ của bệnh nhân ICU, dự báo nguy cơ sepsis (nhãn PhysioNet được dịch
sớm 6 giờ) và phát cảnh báo gần thời gian thực.

* **Phase 1** (đã hoàn thành trước): chuyển pipeline Pandas đơn máy sang HDFS + Spark batch + Kafka +
  Spark Structured Streaming mà **không đổi kết quả tính toán**.
* **Phase 2** (tài liệu này): khép vòng MLOps trên nền đó — huấn luyện **6 thuật toán** từ dữ liệu
  HDFS Gold, theo dõi bằng **MLflow**, chọn và đăng ký **champion**, phục vụ champion trong
  **streaming**, phát lại lịch sử ICU với **nhãn đến trễ**, và **retraining tự động** bằng Airflow với
  cơ chế **champion–challenger** và **rollback**.

## 2. Dữ liệu và thiết kế chống rò rỉ

PhysioNet/CinC 2019: 40.336 bệnh nhân, 1.552.210 giờ ICU, 40 biến lâm sàng + `SepsisLabel`.

Split `holdout_v1` của Phase 1 (8.067 bệnh nhân hold-out) được **giữ nguyên tuyệt đối**. 32.269 bệnh
nhân phát triển được chia lại thành các cohort **rời nhau theo bệnh nhân**, phân tầng theo (bệnh viện,
từng bị sepsis), seed 20261129, kiểm tra SHA-256 khi nạp (`phase2_sim_v1`):

| Cohort | Bệnh nhân | Giờ ICU | Bệnh nhân sepsis | Vai trò |
|---|---:|---:|---:|---|
| train | 18.152 | 699.185 | 1.320 | fit model, fit preprocessor |
| calibration | 3.027 | 115.652 | 220 | chọn ngưỡng (Utility), early stopping |
| promotion | 3.026 | 114.798 | 220 | chọn champion, champion–challenger |
| replay_w1 | 4.032 | 154.366 | 293 | phát lại qua Kafka, nhãn trễ |
| replay_w2 | 4.032 | 154.426 | 293 | phát lại qua Kafka, nhãn trễ |
| holdout (= holdout_v1) | 8.067 | 313.783 | 586 | đánh giá cuối, **một lần** |

Tỷ lệ bệnh nhân sepsis ≈ 7,27% ở mọi cohort. Các quy tắc được cưỡng chế bằng mã (không chỉ ghi
trong tài liệu): tập huấn luyện bị kiểm tra không chứa cohort holdout/calibration/promotion; không bệnh
nhân nào vừa ở train vừa ở validation; ledger nhãn từ chối outcome của bệnh nhân không thuộc replay.

## 3. Kiến trúc

Sơ đồ và mô tả chi tiết: [`FINAL_SYSTEM_ARCHITECTURE.md`](FINAL_SYSTEM_ARCHITECTURE.md).
HDFS (1 NameNode + 2 DataNode) · Spark 4.1.3 standalone (1 master + 2 worker) · Kafka 3.9.1
(`icu.vitals`, `icu.outcomes`, `sepsis.alerts`) · MLflow 3.11 (container, SQLite + artifact store) ·
Airflow 3.2.2 (container) · Streamlit — tất cả bằng Docker Compose (profile `streaming`, `jobs`, `mlops`).

## 4. Xử lý batch và đặc trưng (Phase 2)

Đặc trưng giữ nguyên **hợp đồng 415 chiều** của Phase 1: 83 cột × 5 giờ lookback; 83 cột gồm biến
gốc sau điền khuyết, **trung bình / phương sai mẫu (variance, không phải độ lệch chuẩn) / độ dốc OLS
trượt 6 giờ**, sai phân 1 giờ, qSOFA và NEWS từng phần, trung bình/min/max tích luỹ, và **một** mặt nạ
thiếu duy nhất `EtCO2_mask` (không có mặt nạ cho các xét nghiệm khác). Tất cả tính bằng
`Window.partitionBy(patient_id).orderBy(ICULOS)`, frame kết thúc ở dòng hiện tại (nhân quả).

Điểm mới của Phase 2: preprocessor của Phase 1 được fit trên toàn bộ 32.269 bệnh nhân phát triển — tức
đã "nhìn thấy" cohort calibration, promotion và replay. Phase 2 **fit lại** (trung vị theo tuổi/giới,
chọn cột log theo độ lệch, mean/std) **chỉ trên bệnh nhân train** (tập con tất định 4.000 bệnh nhân,
155.545 giờ) và dựng lại Gold trên cụm:

| Bước (cụm Spark, dữ liệu HDFS) | Giây | Ghi chú |
|---|---:|---|
| Fit preprocessor (train-only) | 211,9 | thứ tự 83 cột được assert bằng Phase 1 |
| Gold `features_p2` (1.552.210 dòng) | 398,8 | executor 1 GB |
| Export snapshot từ HDFS Gold | 125,3 | 5 phần Parquet |

Spark REST API: 2 worker executor chạy 127 task, driver 0 task. Replay pool được export **không kèm
nhãn**.

## 5. Huấn luyện 6 thuật toán

Snapshot `cycle0` (đọc từ HDFS Gold): train 5.000 bệnh nhân / 193.972 giờ / 3.657 giờ dương tính
(tập con tất định của 18.152 bệnh nhân train, dùng chung cho cả 6 thuật toán — giới hạn RAM máy).
Một giao diện huấn luyện chung (`src/phase2/models.py`) với cấu hình riêng từng model
(`configs/phase2_models/*.yaml`, theo mẫu dự án Customer Churn). Mất cân bằng lớp xử lý bằng trọng số
chỉ trên tập train (`class_weight` / `scale_pos_weight` ≤ 40); không SMOTE, không cân bằng lại tập đánh
giá. **Chế độ thực thi: đơn máy, native** (scikit-learn, XGBoost hist, LightGBM, CatBoost; 4 luồng).

**Quy trình đánh giá chung** (`src/phase2/evaluation.py`): ngưỡng của từng model được chọn trên cohort
calibration để tối đa Utility (lưới 0,05–0,95, bước 0,025); chỉ số báo cáo trên cohort promotion.
AUPRC = `sklearn.metrics.average_precision_score` theo giờ bệnh nhân; Utility = normalized clinical
utility của PhysioNet 2019 (dt_early −12 h, dt_optimal −6 h, dt_late +3 h).

### Kết quả (cohort promotion: 3.026 bệnh nhân, 114.798 giờ)

| Thuật toán | AUPRC | AUROC | Utility | Precision | Recall | F1 | Ngưỡng | Train (s) | ms/1k dòng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **0,0969** | **0,7952** | **0,3453** | 0,0660 | 0,5744 | 0,1184 | 0,400 | 92,9 | 8,5 |
| CatBoost | 0,0913 | 0,7787 | 0,3307 | 0,0638 | 0,5615 | 0,1146 | 0,375 | 65,1 | 8,5 |
| Random Forest | 0,0837 | 0,7719 | 0,3154 | 0,0783 | 0,4704 | 0,1343 | 0,325 | 110,8 | 111,3 |
| LightGBM | 0,0822 | 0,7730 | 0,2889 | 0,0683 | 0,4704 | 0,1192 | 0,400 | 23,5 | 11,8 |
| Logistic Regression | 0,0758 | 0,7333 | 0,2782 | 0,0613 | 0,4852 | 0,1089 | 0,600 | 64,5 | 8,2 |
| Decision Tree | 0,0607 | 0,6806 | 0,2736 | 0,0748 | 0,4133 | 0,1267 | 0,700 | 56,7 | 2,4 |

(Thời gian train đo trong lúc máy chạy một tác vụ nền khác — chỉ so sánh tương đối.)

Nhận xét: các mô hình boosting dẫn đầu; AUPRC tuyệt đối thấp là đặc trưng của bài toán (giờ dương
tính ≈ 1,8%). Một lỗi cấu hình LightGBM (early stopping theo logloss mặc định → dừng sau **1 cây**) được
phát hiện khi rà soát bảng, sửa tận gốc và huấn luyện lại **trước** khi đánh giá hold-out
(`reports/phase2/defects_found.json`).

## 6. MLflow Tracking và Model Registry

Experiment `sepsis_multimodel_training`: mỗi run ghi thuật toán, siêu tham số, dataset/split version,
SHA-256 của split và của thứ tự đặc trưng, preprocessing version, git commit, chế độ thực thi, thời gian
train, độ trễ suy luận, kích thước model, các chỉ số validation, ma trận nhầm lẫn, đường cong ngưỡng,
phiên bản thư viện, và model (pyfunc bao một *bundle* gồm model + preprocessor + thứ tự 415 đặc trưng +
ngưỡng). Không ghi dữ liệu bệnh nhân.

**Chính sách chọn champion** (cố định trong `configs/phase2.yaml` trước khi so sánh): xếp hạng theo
AUPRC trên cohort promotion; điều kiện đủ: AUPRC ≥ 0,05, Utility > 0, độ trễ ≤ 2.000 ms/1k dòng. Cả 6
đều đủ điều kiện; **XGBoost** thắng và được đăng ký `sepsis_prediction_model` **version 1**, alias
`@champion` (tag: thuật toán, cycle, snapshot, ngưỡng, chỉ số, hợp đồng đặc trưng).

**Kiểm tra tương thích triển khai:** cả 6 bundle được nạp và chấm điểm bên trong image Spark (môi
trường executor) và image Airflow (`reports/phase2/deployment_compatibility.json`).

## 7. Đánh giá hold-out cuối (một lần, sau khi chọn)

| Mô hình (8.067 bệnh nhân, 313.783 giờ) | AUPRC | AUROC | Utility | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Phase 2 champion — XGBoost v1 (ngưỡng 0,40) | 0,1080 | 0,8124 | 0,3600 | 0,0631 | 0,6132 | 0,1145 |
| Phase 1 `reference_baseline_v1` (ngưỡng 0,45) | 0,1149 | 0,8286 | 0,3926 | 0,0650 | 0,6599 | 0,1183 |

Champion Phase 2 **kém hơn** baseline Phase 1. Đây không phải so sánh cùng điều kiện: Phase 1 huấn
luyện trên 32.269 bệnh nhân với CV 7 giờ; Phase 2 trên 5.000 bệnh nhân với một cấu hình định trước.
Hold-out không được dùng để thay đổi bất cứ quyết định nào.

## 8. Suy luận phân tán và streaming với champion

* **Batch:** `mapInPandas` + broadcast bundle trên cụm — 308.792 giờ của 2 cohort replay trong
  **44,3 s** (v1; v2: 35,2 s), ghi `gold/predictions_p2` trên HDFS.
* **Streaming:** job Structured Streaming trên cụm phân giải `models:/sepsis_prediction_model@champion`
  → **ghim version 1** (`xgboost-v1`, ngưỡng 0,40) lúc khởi động, kiểm tra hợp đồng + smoke test,
  broadcast một lần; `artifacts/phase2/deployed_model.json` ghi version thực sự đang chạy. Mỗi dòng dự
  đoán/cảnh báo mang `model_version` và `scored_at_ms`. Ngữ nghĩa chống trùng, trạng thái theo bệnh
  nhân và cảnh báo theo chuyển trạng thái của Phase 1 được giữ nguyên.

## 9. Phát lại lịch sử ICU và nhãn trễ

Producer (`stream_producer.py --cohort replay_w1`) phát lại 250 bệnh nhân (chọn tất định, seed
20261129): 8 ca nhập viện / giờ mô phỏng, nhiều bệnh nhân đồng thời, thứ tự giờ ICU của từng bệnh nhân
được giữ nguyên, đồng hồ mô phỏng `sim_event_time` (gốc 2026‑01‑01, **mô phỏng**). `icu.vitals` **không
chứa nhãn**; khi episode kết thúc + 6 giờ mô phỏng, nhãn từng giờ được phát lên `icu.outcomes`.

| Đo được | Giá trị |
|---|---:|
| Sự kiện vitals đã phát (gồm 188 bản trùng cố ý) | 9.617 |
| Giờ bệnh nhân được chấm (duy nhất) | 9.429 / 9.429 |
| Cảnh báo phát ra | 236 |
| Streaming = batch (trùng từng bit) | **9.429 / 9.429**, 0 chấm hai lần, 0 bất đồng quyết định |
| Outcome nhận vào ledger | 250 chấp nhận, 0 từ chối; chạy lại đọc 0 bản mới (idempotent) |
| Độ trễ nạp→chấm (trung vị theo batch) | 25,7 s · 64,1 s (batch tồn đọng 8.754 dòng) · 29,1 s |

Ledger (`src/phase2/outcomes.py`) cưỡng chế: chỉ bệnh nhân replay; episode hoàn tất; thời điểm phát ≥
xuất viện + độ trễ; số nhãn = số giờ; giờ duy nhất và tăng; nhãn ∈ {0,1}; outcome trùng bị bỏ.

## 10. Retraining tự động, champion–challenger, rollback

DAG `sepsis_phase2_retraining` (Airflow 3 SDK): `discover_outcomes → check_eligibility →
retrain_and_decide → publish_report`. Bỏ qua có chủ đích khi < 200 bệnh nhân mới có nhãn; huấn luyện
chạy trong pool `sepsis_training` (1 slot) để không tranh RAM; snapshot bất biến, định danh bằng hash tập
bệnh nhân (tập không đổi → không huấn luyện lại); bệnh nhân chỉ được đánh dấu "đã dùng" sau khi chu kỳ
thành công. Promotion chỉ khi challenger tốt hơn champion ≥ 0,002 AUPRC trên **cùng** cohort promotion
và không mất quá 0,01 Utility, kèm smoke test; nếu không, champion được giữ và challenger được đăng ký
với alias `@challenger`. Rollback: `python scripts/phase2/rollback_champion.py`.

**Chu kỳ thực tế đã chạy** (Airflow 3.2.2 trong Docker, `airflow dags test`, cả 4 task thành công):

* `cycle1`: snapshot = 5.000 bệnh nhân train + **250 bệnh nhân replay_w1** có nhãn trễ (9.429 giờ,
  229 giờ dương tính) → 5.250 bệnh nhân / 203.401 giờ. **Cả 6 thuật toán** được huấn luyện lại.

| Vai trò (cohort promotion) | Thuật toán | AUPRC | Utility |
|---|---|---:|---:|
| champion trước (v1) | XGBoost | 0,0969 | 0,3453 |
| ứng viên tốt nhất | **CatBoost** | **0,1002** | 0,3439 |
| ứng viên | XGBoost | 0,0907 | 0,3166 |
| ứng viên | Random Forest | 0,0810 | 0,3129 |
| ứng viên | LightGBM | 0,0797 | 0,2922 |
| ứng viên | Logistic Regression | 0,0758 | 0,2857 |
| ứng viên | Decision Tree | 0,0638 | 0,2586 |

  Quyết định: **promote CatBoost → `sepsis_prediction_model` v2** (AUPRC +0,00323 ≥ 0,002; Utility
  −0,00140 ≤ 0,01; smoke test đạt); v1 thành `@previous_champion`. Mức tăng nhỏ, một lần chạy, một
  cohort — đây là minh hoạ cơ chế, không phải kết luận thống kê về thuật toán.
* `cycle2` (chạy ngay sau): **bỏ qua** — 0 bệnh nhân mới có nhãn (< 200), champion giữ nguyên.
  Sau khi replay thêm 40 bệnh nhân, chạy lại vẫn **bỏ qua** (40 < 200). Mọi lần bỏ qua được lưu trong
  `retraining_summary.json` → `cycles[cycle2].attempts` (cổng điều kiện dùng chung
  `retraining.eligibility`, DAG và CLI gọi cùng một hàm; bỏ qua không ghi đè bằng chứng cũ).
* Diễn tập rollback: champion 2 → 1 → 2 (`reports/phase2/rollback_drill.json`).
* **Triển khai có kiểm soát:** job streaming được khởi động lại, ghim `catboost-v2` (ngưỡng 0,425),
  phát lại 40 bệnh nhân replay_w2: 1.436/1.436 giờ trùng từng bit với suy luận batch của v2 trên cụm
  (35,2 s cho 308.792 dòng); 31 cảnh báo (`p2_stream_cluster_v2.json`, `p2_stream_vs_batch_v2.json`).

### 10.1. Lần kiểm chứng cuối trước khi đóng băng mã (30/11/2026)

Chạy lại toàn bộ chuỗi trên cụm (volume HDFS/Kafka giữ nguyên, không train lại, không đụng hold-out).
Tổng hợp có commit: **`reports/phase2/final_stabilization.json`** (sinh tự động từ các log và báo cáo
bên dưới; thư mục `logs/` không được commit theo `.gitignore`).

| Bước | Kết quả đo được | Bằng chứng |
|---|---|---|
| Streaming ghim `@champion` | `catboost-v2`, ngưỡng 0,425; dòng `READY` in ra rồi mới chạy producer | `logs/p2_final_demo_stream.log` |
| Producer replay_w2 (40 bệnh nhân) | 1.464 sự kiện vitals (1.436 giờ + 28 bản trùng cố ý), 40 outcome; offset Kafka `icu.vitals` +1.464, `icu.outcomes` +40 | `logs/p2_final_demo_producer.log` |
| Chấm điểm | **1.436 giờ** (trùng bị loại), 31 cảnh báo, 0 lỗi, 1.462 task trên 2 executor, 0 trên driver | `reports/phase2/p2_final_demo.json` |
| Streaming = batch | **1.436 / 1.436** trùng từng bit, 0 chấm hai lần, `max_abs_diff` 0 | `reports/phase2/p2_final_demo_vs_batch.json` |
| Cảnh báo tới Kafka | `sepsis.alerts` +31 = 31 cảnh báo | offset trước/sau trong mục này |
| Ledger | 40 outcome đều là bản trùng (cùng 40 bệnh nhân đã có) → 0 chấp nhận | `logs/p2_final_collect_outcomes.log` |
| Airflow `dags test` | `check_eligibility` **bỏ qua**: 40 < 200; ghi `cycles[cycle2].attempts` với `trigger: "airflow"` | `logs/p2_final_airflow_dag.log`, `retraining_summary.json` |
| Streamlit AppTest (6 trang) | 0 exception; trang Real-time: deployed `catboost v2`, champion v2, 1.436 sự kiện, 40 bệnh nhân, 31 cảnh báo | `reports/phase2/streamlit_apptest.json` |
| Định danh model | `bundle_sha256` = hash nội dung file (tên + byte), không phụ thuộc thời điểm tải; v2 = `a3fa6414…`, v1 = `d9687f10…` | `src/phase2/serving.py::content_sha256`, test hồi quy |

Lần chạy `demo_2244` (29/11) chấm 0 dòng vì producer được chạy trước khi query chốt offset Kafka; tín
hiệu `READY` được thêm để loại bỏ lỗi thao tác này và lần chạy cuối ở trên xác nhận cách làm mới.

## 11. Khả năng mở rộng

Phase 1 (giữ nguyên, 10/2026): Spark local[*] nhanh hơn Pandas 4,0× (1x) và 8,0× (5x), cụm Docker 2 worker nhanh hơn 3,3× và 5,1×; 31 triệu dòng trong 568 s
(Spark local[*] 12 luồng). Phase 2 bổ sung thí nghiệm **tài nguyên** (11/2026, cùng khối lượng 1x =
1.552.210 dòng, executor 1 GB). **Hai thí nghiệm không so sánh trực tiếp được với nhau**: khác thời điểm,
khác bộ nhớ executor (1,6 GB so với 1 GB) và khác tải nền trên máy; mỗi hình trong
`reports/phase2/figures/` ghi rõ phase, workload, cohort và cấu hình (`figures/INDEX.json`).

| Cấu hình | Giây | Dòng/giây | Tăng tốc |
|---|---:|---:|---:|
| 1 executor × 1 core | 321,9 | 4.823 | 1,00× |
| 1 executor × 2 core | 230,6 | 6.732 | 1,40× |
| 2 executor × 2 core | không hoàn tất | — | — |

Cấu hình 4 core thất bại: hai executor 1 GB chạy đồng thời liên tục bị mất (ExecutorLostFailure) khi host chỉ còn ~1,4 GiB RAM trống; được ghi nhận là *không có số đo*, không ngoại suy. Tăng tốc 1,40× thay vì 2× do chi phí cố định (khởi động JVM, dựng plan, broadcast model) và do máy đang chạy tác vụ khác. Mọi executor nằm trên **một** máy vật lý — đây là phân bổ tài nguyên trong một máy, không phải mở rộng đa máy.

## 12. Hạn chế và hướng phát triển

Xem [`FINAL_LIMITATIONS.md`](FINAL_LIMITATIONS.md). Hướng phát triển: huấn luyện phân tán
(SparkXGBClassifier) trên toàn bộ cohort train; adapter phục vụ cho model Spark MLlib; hot-swap model
có kiểm soát; Prometheus/Grafana và giám sát drift; nhãn phát dần theo giờ; triển khai đa máy.
