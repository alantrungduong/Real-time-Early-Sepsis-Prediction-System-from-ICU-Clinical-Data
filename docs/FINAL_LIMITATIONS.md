# Hạn chế và những gì chưa làm (Phase 1 + Phase 2)

> Viết để đưa thẳng vào mục "Hạn chế" của báo cáo. Mỗi dòng nói rõ: điều gì, vì sao, ảnh hưởng gì.

## 1. Phạm vi lâm sàng

* Nguyên mẫu học thuật. Không phải thiết bị y tế, không được dùng cho bệnh nhân thật.
* Dữ liệu PhysioNet 2019 là dữ liệu hồi cứu đã khử định danh; "streaming" là **phát lại lịch sử**,
  không phải nguồn giường bệnh thật. Đồng hồ (`sim_event_time`, thời điểm nhập viện/xuất viện) là
  **mô phỏng**, gốc 2026‑01‑01 — kho dữ liệu không có lịch thật.

## 2. Phần cứng và môi trường đo

* **Một máy vật lý** (Ryzen 5 5500U, 23,3 GiB RAM). "Cụm" là các container trên cùng máy: chứng minh
  tính phân tán (task trên 2 executor, block trên 2 DataNode) nhưng **không** chứng minh tăng tốc nhờ
  thêm máy.
* Trong suốt phiên Phase 2 có **một dự án khác của người dùng chạy song song** (nhiều tiến trình Python
  chiếm ~3,5 GiB RAM và CPU). RAM trống chỉ 2–4 GiB. Hệ quả:
  * máy ảo Docker giới hạn 6,2 GB; executor 1 GB; streaming Phase 2 dùng 1 executor × 2 core;
  * thời gian huấn luyện/benchmark Phase 2 bị nhiễu bởi tải nền → chỉ có giá trị tương đối trong
    cùng phiên, không phải số đo sạch;
  * mỗi cấu hình chạy **một lần**, không có khoảng tin cậy.

* Benchmark tài nguyên chỉ hoàn tất 2/3 cấu hình (1 và 2 core); cấu hình 2 executor × 2 core bị mất executor do thiếu RAM.
* Thí nghiệm mở rộng Phase 1 (10/2026, executor 1,6 GB, Spark local[*] 12 luồng) và thí nghiệm tài
  nguyên Phase 2 (11/2026, executor 1 GB) **không so sánh trực tiếp được**.
* Lần kiểm chứng cuối (30/11) chạy khi host chỉ còn ~0,4–1,8 GiB RAM trống; độ trễ nạp→chấm đo được
  (p50 ~28–39 s theo batch) phản ánh điều kiện đó.

## 2b. Tái lập trên máy khác

* Dữ liệu PhysioNet, split Phase 2 theo bệnh nhân, snapshot, model, MLflow DB và dự đoán theo bệnh
  nhân **không** được commit (bảo mật, dung lượng). Clone mới phải chạy lại phần chuẩn bị trong
  `FINAL_DEMO_GUIDE.md` mục 0 (Gold ~13 phút, train ~8 phút). Split là tất định (kiểm tra SHA-256),
  nhưng số liệu huấn luyện không được đảm bảo trùng từng chữ số giữa các máy/phiên bản thư viện, và
  hold-out **không** được đánh giá lại. Việc tái lập trên máy sạch **chưa được thử**.

## 3. Huấn luyện Phase 2

* **Huấn luyện đơn máy (native)** cho cả 6 thuật toán (scikit-learn, XGBoost, LightGBM, CatBoost).
  Dữ liệu huấn luyện xuất phát từ HDFS Gold (Spark đọc và export snapshot), nhưng bản thân việc fit
  **không phân tán**. Spark MLlib / SparkXGBClassifier không được dùng vì: (i) model MLlib không gọi
  được trong hàm trạng thái Python của streaming nếu không viết adapter riêng; (ii) RAM không đủ để
  chạy thêm executor huấn luyện.
* **Cohort huấn luyện thu gọn:** 5.000 bệnh nhân (193.972 giờ) chọn tất định từ 18.152 bệnh nhân train,
  dùng chung cho cả 6 thuật toán. Preprocessor được fit trên 4.000 bệnh nhân train (tập con tất định).
  Phase 1 train trên 32.269 bệnh nhân → **so sánh với Phase 1 không cùng khối lượng dữ liệu**.
* **Ngân sách siêu tham số nhỏ:** một cấu hình định trước cho mỗi thuật toán (`configs/phase2_models/`),
  không grid search. Kết quả phản ánh cấu hình đó, không phải giới hạn của thuật toán.
* Early stopping của XGBoost/LightGBM/CatBoost theo dõi cohort **calibration** — cũng là cohort chọn
  ngưỡng. Cohort **promotion** (dùng chọn champion) và hold-out không bị chạm.
* Champion Phase 2 (XGBoost) **kém hơn** baseline Phase 1 trên hold-out (AUPRC 0,1080 so với 0,1149) —
  phù hợp với việc chỉ dùng ~15% lượng bệnh nhân huấn luyện. Không che giấu.
* CatBoost: số luồng khi dự đoán để mặc định của thư viện (CatBoost cấm `set_params` sau khi fit).
* Một lỗi cấu hình LightGBM (early stopping theo logloss mặc định → dừng sau 1 cây) đã được phát hiện
  khi rà soát kết quả, sửa tận gốc và **huấn luyện lại** trước khi đánh giá hold-out; run lỗi được gắn
  tag `invalid` và xoá mềm trong MLflow (`reports/phase2/defects_found.json`).

## 4. Streaming và triển khai

* Streaming Phase 2 chạy trên cụm với **1 executor** (giới hạn RAM). Độ trễ nạp→chấm trung vị ở các
  batch tồn đọng lên tới ~64 s vì producer phát nhanh hơn khả năng xử lý (tính lại toàn bộ lịch sử
  bệnh nhân mỗi lần cập nhật); phù hợp sinh hiệu theo giờ, không phù hợp dữ liệu sóng liên tục.
* Model mới chỉ được dùng khi **khởi động lại** job streaming (ghim version khi khởi động) — có chủ
  đích, nhưng không có hot-swap.
* Kafka client (`confluent_kafka`) bị **chính sách Application Control của máy chặn** trên host →
  producer và bộ thu outcome chạy trong container.
* Các vùng streaming của Phase 2 (Bronze/Silver/Gold stream) nằm trên HDFS; bản sao phục vụ dashboard
  nằm trên ổ đĩa host (dashboard không đọc HDFS).
* Airflow chạy bằng `airflow dags test` (thực thi thật từng task, không cần scheduler) trong container
  chạy với uid 0 để ghi được thư mục do container Spark (root) tạo — chỉ phù hợp môi trường demo.
  Scheduler và giao diện web Airflow (cổng 8088) **chưa** được chạy/kiểm chứng. Image Airflow không
  cài pytest; test DAG chạy trên host bị bỏ qua (thiếu Airflow SDK trên Windows).
* Với `--starting-offsets latest`, producer **phải** được chạy sau dòng `READY` của job streaming; sự
  kiện gửi trước đó không được đọc (lần chạy `demo_2244` ngày 29/11 chấm 0 dòng vì lý do này — lỗi
  thao tác, không phải lỗi tính toán). Job chỉ kiểm tra "query đã báo tiến độ", không kiểm tra producer.
* Producer chọn bệnh nhân tất định theo seed: chạy lại cùng `--cohort --patients` phát lại **cùng**
  bệnh nhân, nên outcome của họ là bản trùng trong ledger (bị loại đúng) và không làm tăng số bệnh nhân
  mới cho retraining.
* Khi dừng job streaming ở chế độ **local trên Windows** xuất hiện `java.lang.StackOverflowError` trong
  luồng thực thi stream (có cả ở mã trước khi sửa); job vẫn kết thúc `errors=none`. Không xuất hiện ở
  chế độ cụm. Chưa điều tra nguyên nhân gốc vì ngoài phạm vi demo.
* `bundle_sha256` trong các báo cáo **trước** 30/11 (`p2_stream_cluster*.json`, `demo_2244.json`) là
  hash của file zip (phụ thuộc thời điểm tải), nên cùng v2 có hai giá trị khác nhau. Từ 30/11 hash được
  tính trên tên + nội dung file (tất định); các báo cáo cũ được giữ nguyên làm bằng chứng lịch sử.

## 5. Nhãn trễ và retraining

* Nhãn được phát **một lần khi episode kết thúc** (+6 giờ mô phỏng), không phát dần theo giờ.
* Retraining thêm bệnh nhân replay có nhãn vào tập train **tích luỹ**; không có cơ chế quên/cửa sổ trượt.
* Ngưỡng `min_new_patients = 200` và chính sách promotion được cố định trước khi chạy.

## 6. Ngoài phạm vi / chưa làm

| Hạng mục | Trạng thái |
|---|---|
| Prometheus / Grafana | Ngoài phạm vi (quyết định phạm vi cuối); số liệu vận hành có trong báo cáo JSON của từng job |
| Phát hiện drift | Ngoài phạm vi |
| CI/CD mở rộng | Ngoài phạm vi; bộ test chạy bằng `pytest` cục bộ |
| Data Lakehouse (Iceberg/Delta…) | Ngoài phạm vi — giữ Data Lake HDFS + Parquet + Medallion |
| Huấn luyện phân tán (MLlib/XGBoost4J-Spark) | Ngoài phạm vi — lý do ở mục 3 |
| Benchmark 4 core | Không có số đo (thiếu RAM), không ngoại suy |
| Event time thật + watermark | Không áp dụng: dữ liệu không có đồng hồ thật |
| Bảo mật (Kerberos HDFS, TLS/SASL Kafka, xác thực MLflow) | Ngoài phạm vi môn học |
