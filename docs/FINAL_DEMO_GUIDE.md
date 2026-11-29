# Hướng dẫn demo cuối kỳ (Phase 1 + Phase 2)

> Mọi lệnh dưới đây đã được chạy thật trên máy phát triển ngày 29/11/2026 (Windows 11, Docker
> Desktop, Git Bash). Chạy từ thư mục gốc repo. Với Git Bash đặt `export MSYS_NO_PATHCONV=1`
> trước các lệnh `docker exec`. **Nguyên mẫu nghiên cứu — không phải công cụ chẩn đoán.**

## 0. Chuẩn bị một lần (không trình chiếu)

```bash
pip install -r requirements.txt lightgbm catboost         # host: Python 3.11+ có PySpark 4.1.3, mlflow
docker compose -f docker/compose.yaml build                 # image Spark (có mlflow-skinny, lightgbm, catboost)
docker compose -f docker/compose.yaml --profile mlops build # MLflow + Airflow
# Phase 1 (đã làm): dữ liệu PhysioNet trong HDFS và các vùng Bronze/Silver/Gold — xem DEMO_BIGDATA.md mục 0
python -c "from src.phase2.splits import build_and_write; build_and_write()"   # split Phase 2 (tất định)
docker compose -f docker/compose.yaml --profile jobs run --rm -e SPARK_EXECUTOR_MEMORY=1g -e SPARK_DRIVER_MEMORY=1g \
  spark-client python scripts/phase2/build_gold_p2.py      # Gold features_p2 trên HDFS + snapshot (~13 phút)
python scripts/phase2/train_models.py --snapshot cycle0 --cycle cycle0   # 6 model + champion (~8 phút)
python scripts/phase2/evaluate_holdout.py                  # hold-out, MỘT lần
```

## 1. Khởi động hệ thống (≈ 2 phút)

```bash
docker compose -f docker/compose.yaml --profile streaming --profile mlops up -d \
  namenode datanode-1 datanode-2 spark-master spark-worker-1 spark-worker-2 kafka mlflow
python -m streamlit run app/streamlit_app.py               # http://localhost:8501
```

| Giao diện | URL | Chỉ ra |
|---|---|---|
| Spark Master | http://localhost:8080 | 2 worker ALIVE |
| HDFS NameNode | http://localhost:9870 | 2 DataNode; `/sepsis/gold/features_p2` |
| MLflow | http://localhost:5000 | experiment `sepsis_multimodel_training` (6 run), model `sepsis_prediction_model` + alias |
| Streamlit | http://localhost:8501 | trang *Real-time pipeline*, *Model management* |

## 2. Dữ liệu từ HDFS Gold (≈ 1 phút)

```bash
docker exec sepsis-bigdata-namenode-1 hdfs dfs -du -s -h /sepsis/silver/patient_hours /sepsis/gold/features_p2 /sepsis/gold/predictions_p2
```
Ý chính: Gold Phase 2 dựng lại trên cụm với preprocessor **fit chỉ trên bệnh nhân train**; snapshot
huấn luyện được Spark đọc từ HDFS (`reports/phase2/gold_p2_build.json`).

## 3. Sáu model + MLflow + champion (≈ 2 phút)

Mở MLflow → experiment `sepsis_multimodel_training` → so sánh 6 run (cột `val_AUPRC`). Mở
*Model management* trong Streamlit: bảng 6 model, champion, quyết định chọn. Mở **Models →
`sepsis_prediction_model`**: alias `champion`.

## 4. Streaming với champion đã ghim — terminal 1 (≈ 1 phút)

```bash
docker compose -f docker/compose.yaml --profile jobs run --rm -e SPARK_CORES_MAX=2 -e SPARK_EXECUTOR_MEMORY=1g \
  -e SPARK_DRIVER_MEMORY=1g -e MLFLOW_TRACKING_URI=http://mlflow:5000 spark-client \
  python scripts/bigdata/run_streaming.py --source kafka --bootstrap kafka:9092 --label demo_$(date +%H%M) \
  --model-uri models:/sepsis_prediction_model@champion --serving-dir file:///opt/sepsis/data/lake/serving_demo_p2 \
  --starting-offsets latest --run-seconds 600 --trigger-seconds 5 --partitions 8 --report-dir /opt/sepsis/reports/phase2
```
Dòng `pinned models:/sepsis_prediction_model@champion -> catboost-v2 (threshold 0.425)` xác nhận version
được ghim (champion hiện tại sau cycle1; trước cycle1 là `xgboost-v1`). **Chỉ chạy producer (mục 5) sau
dòng `READY: Kafka offsets fixed for both queries`.** Dòng `pinned` in ra *trước* khi query khởi động;
với `--starting-offsets latest`, sự kiện gửi trước READY sẽ không được đọc (buổi chạy `demo_2244` chấm
0 dòng, nhiều khả năng vì lý do này).
Ý chính: alias được phân giải thành **một version cụ thể** lúc khởi động, kiểm tra hợp đồng + smoke
test, rồi broadcast; `artifacts/phase2/deployed_model.json` được ghi.

## 5. Replay lịch sử ICU + nhãn trễ — terminal 2 (≈ 2 phút)

```bash
docker exec -w /opt/sepsis sepsis-bigdata-spark-master-1 python scripts/bigdata/stream_producer.py \
  --cohort replay_w2 --patients 40 --bootstrap kafka:9092 --hour-interval 0.5 --admissions-per-hour 4 \
  --label-delay-hours 6 --duplicate-every 50
```
Ý chính: bệnh nhân **replay** (không phải hold-out), nhập viện so le, đồng hồ mô phỏng; `icu.vitals`
**không có nhãn**; nhãn đi trên `icu.outcomes` 6 giờ mô phỏng sau khi xuất viện.

> Producer chạy trong container vì chính sách Application Control của máy chặn DLL `confluent_kafka` trên host.

## 6. Dashboard (≈ 1,5 phút)

```bash
SEPSIS_SERVING_DIR=data/lake/serving_demo_p2 python -m streamlit run app/streamlit_app.py
```
*Real-time pipeline*: model đang triển khai vs champion registry vs Phase 1; số sự kiện, cảnh báo,
dòng thời gian rủi ro với ngưỡng **đọc từ metadata model**.
(Dữ liệu đã có sẵn của lần chạy bằng chứng: `SEPSIS_SERVING_DIR=data/lake/serving_p2` — 9.429 sự kiện, 250 bệnh nhân.)

## 7. Nhãn trễ → retraining → champion–challenger (≈ 2 phút)

```bash
docker exec -w /opt/sepsis -e PYTHONPATH=/opt/sepsis sepsis-bigdata-spark-master-1 \
  python scripts/phase2/collect_outcomes.py --kafka kafka:9092          # ledger (idempotent)
docker compose -f docker/compose.yaml --profile mlops run --rm airflow bash -c \
  "airflow db migrate >/dev/null; airflow pools set sepsis_training 1 x; airflow dags test sepsis_phase2_retraining"
```
Kết quả: `reports/phase2/retraining_summary.json` (promote hoặc giữ nguyên, kèm lý do). Nếu chưa đủ
`min_new_patients` bệnh nhân mới có nhãn, DAG **bỏ qua** một cách có chủ đích.

## 8. Rollback (≈ 30 giây)

```bash
python scripts/phase2/rollback_champion.py --show
python scripts/phase2/rollback_champion.py        # champion <-> previous_champion (chỉ khi đã có previous)
```
Streaming tiếp tục phục vụ version đã ghim cho tới khi được khởi động lại.

## 9. Dự phòng

Nếu cụm không chạy: toàn bộ bằng chứng đã lưu ở `reports/phase2/` (JSON + hình trong
`reports/phase2/figures/`), dashboard vẫn mở được trên dữ liệu serving đã lưu.

## Tắt

```bash
docker compose -f docker/compose.yaml --profile streaming --profile mlops --profile jobs down   # GIỮ volume
```
Không dùng `down -v`.
