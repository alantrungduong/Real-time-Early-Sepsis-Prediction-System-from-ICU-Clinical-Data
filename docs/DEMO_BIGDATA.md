# Kịch bản demo 5–10 phút — Pipeline Big Data cảnh báo sớm nhiễm khuẩn huyết

> **Nguyên mẫu nghiên cứu — không phải công cụ chẩn đoán lâm sàng.**

Kịch bản được diễn tập hai lần trên cụm thật ngày 19/10/2026. Lần thứ hai chạy **đúng từng lệnh
PowerShell trong tài liệu này**: 925 sự kiện được phát, 903 giờ bệnh nhân được chấm, 26 cảnh báo,
903/903 giờ trùng khớp từng bit với batch (`reports/bigdata/demo_20261019_1045.json`,
`demo_check.json`). Lần thứ nhất: `demo_live.json`, `stream_vs_batch_demo_live.json`. Các lệnh dưới đây là
**PowerShell**, chạy từ thư mục gốc của repo.

> Nếu dùng Git Bash thay cho PowerShell, đặt `export MSYS_NO_PATHCONV=1` trước các lệnh
> `docker exec`; nếu không, Git Bash sẽ đổi `/opt/...` thành `C:/Program Files/Git/opt/...`.

---

## 0. Chuẩn bị một lần (trước buổi demo, không trình chiếu)

Chỉ cần làm một lần trên máy; dữ liệu HDFS và Kafka nằm trong Docker volume nên còn nguyên sau
khi tắt máy.

```powershell
docker compose -f docker/compose.yaml build                         # ~10 phút lần đầu
docker compose -f docker/compose.yaml --profile streaming up -d
docker exec sepsis-bigdata-namenode-1 hdfs dfs -mkdir -p /sepsis/landing
docker exec sepsis-bigdata-namenode-1 hdfs dfs -put -f -t 8 /landing/physionet /sepsis/landing/   # ~16 phút
docker compose -f docker/compose.yaml --profile jobs run --rm spark-client `
  python scripts/bigdata/run_batch_pipeline.py --label spark_cluster_1x `
  --raw-dir hdfs://namenode:8020/sepsis/landing/physionet                                         # ~8 phút
docker compose -f docker/compose.yaml --profile jobs run --rm spark-client `
  python scripts/bigdata/export_cluster_predictions.py                                            # cho bước 7
```

## 1. Năm phút trước khi bắt đầu

**Chọn đúng trình thông dịch Python.** Mọi lệnh `python` phải chạy trên môi trường đã cài
`requirements.txt`, tức PySpark 4.1.3 và Streamlit trong *cùng* một trình thông dịch. Trên máy
phát triển, `python` trong PowerShell trỏ tới một Python 3.11 khác không có Streamlit, nên cần
kích hoạt Anaconda trước:

```powershell
conda activate base
# hoặc: $env:PATH = "C:\Users\trung\anaconda3;C:\Users\trung\anaconda3\Scripts;" + $env:PATH
python -c "import pyspark, streamlit; print(pyspark.__version__)"   # phải in 4.1.3
```

Preflight bên dưới cũng kiểm tra điều này (dòng `Python environment`).

```powershell
docker desktop start
docker compose -f docker/compose.yaml --profile streaming up -d
python scripts/bigdata/demo_preflight.py --create-topics
Remove-Item -Recurse -Force data\lake\serving_demo -ErrorAction SilentlyContinue
```

**Kết quả mong đợi** (khoảng 1 phút):

```
  [PASS] Python environment                     C:\Users\trung\anaconda3\python.exe (pyspark 4.1.3)
  [PASS] Docker daemon                          Docker server 29.2.1
  [PASS] Frozen model on disk                   frozen reference_baseline_v1 found
  [PASS] HDFS: out of safe mode, 2 DataNodes    safemode OFF, Live datanodes (2):
  [PASS] Spark: master + 2 workers              master ALIVE, 2 ALIVE workers, 4 cores
  [PASS] HDFS lake: Bronze/Silver/Gold          zones present: physionet_raw, patient_hours, features_v1, predictions_v1
  [PASS] Kafka topics                           topics icu.vitals, sepsis.alerts

READY for the live demo.
```

Có bất kỳ dòng `FAIL` nào → chuyển ngay sang **phương án dự phòng** ở mục 9, không gỡ lỗi trực
tiếp trước hội đồng.

---

## 2. Hạ tầng Docker và Spark worker (≈ 1 phút)

```powershell
docker compose -f docker/compose.yaml ps --format "table {{.Service}}\t{{.Status}}"
```

Mong đợi: `namenode`, `datanode-1`, `datanode-2`, `spark-master`, `spark-worker-1`,
`spark-worker-2`, `kafka` đều `Up`.

Mở trình duyệt:

| Giao diện | URL | Cần chỉ ra |
|---|---|---|
| Spark Master | http://localhost:8080 | 2 worker **ALIVE**, tổng 4 core |
| HDFS NameNode | http://localhost:9870 → *Datanodes* | 2 DataNode **In Service** |

**Ý chính:** cụm gồm 1 NameNode + 2 DataNode (replication 2), 1 Spark master + 2 worker, và
Kafka — tất cả chạy bằng Docker Compose.

## 3. HDFS Bronze / Silver / Gold (≈ 1 phút)

```powershell
docker exec sepsis-bigdata-namenode-1 hdfs dfs -du -s -h /sepsis/landing/physionet "/sepsis/bronze/*" "/sepsis/silver/*" "/sepsis/gold/*"
```

Mong đợi (cột 1 là dữ liệu, cột 2 là dung lượng gồm cả bản sao — gấp đôi vì replication 2):

```
243.2 M  486.5 M  /sepsis/landing/physionet
28.4 M   56.9 M   /sepsis/bronze/physionet_raw
17.0 M   34.0 M   /sepsis/silver/patient_hours
170.4 M  340.7 M  /sepsis/gold/features_v1
8.1 M    16.2 M   /sepsis/gold/predictions_v1
(thêm các dòng /sepsis/*/stream_* của những lần chạy streaming trước)
```

Chứng minh block nằm trên **cả hai** DataNode:

```powershell
docker exec sepsis-bigdata-namenode-1 hdfs fsck /sepsis/gold/predictions_v1 -files -blocks -locations 2>$null | Select-String "DatanodeInfoWithStorage" | Select-Object -First 2
```

Mong đợi: mỗi block có `Live_repl=2` và hai mục `DatanodeInfoWithStorage[...]` mang **hai địa
chỉ IP khác nhau**, tức cùng một block nằm trên cả hai DataNode.

**Ý chính:** 40.336 tệp thô (243 MB) → Bronze Parquet 28 MB → Silver 17 MB → Gold 415 đặc
trưng. Nạp 40.336 tệp nhỏ vào HDFS mất 956 giây, cùng dung lượng dưới dạng một tệp chỉ mất 5,4
giây (chậm hơn 177 lần) — bài toán small files.

## 4. Khởi động Spark Structured Streaming — terminal 1 (≈ 1 phút)

Nhãn được sinh theo ngày giờ để **mỗi buổi demo là một lần chạy mới**. Nếu dùng lại một nhãn cũ,
job sẽ khôi phục checkpoint và trạng thái cũ: 30 bệnh nhân bị coi là đã chấm, và demo sẽ hiện 0
sự kiện.

```powershell
$label = "demo_" + (Get-Date -Format "yyyyMMdd_HHmm")
docker compose -f docker/compose.yaml --profile jobs run --rm spark-client `
  python scripts/bigdata/run_streaming.py --source kafka --label $label `
  --starting-offsets latest --serving-dir file:///opt/sepsis/data/lake/serving_demo `
  --run-seconds 300 --trigger-seconds 5
```

Đợi khoảng 50 giây tới dòng (nhãn sẽ khác):

```
Streaming 'demo_20261019_1030' source=kafka master=spark://spark-master:7077
  lake=hdfs://namenode:8020/sepsis
  checkpoints=hdfs://namenode:8020/sepsis/_checkpoints/streaming/demo_20261019_1030
```

**Ý chính:** driver chạy trong container `spark-client`, executor chạy trên 2 worker; trạng
thái từng bệnh nhân và checkpoint nằm trên HDFS. `--starting-offsets latest` khiến job chỉ xử lý
sự kiện phát ra trong buổi demo.

## 5. Producer phát sự kiện ICU vào Kafka — terminal 2 (≈ 1,5 phút)

```powershell
docker exec -w /opt/sepsis sepsis-bigdata-spark-master-1 python scripts/bigdata/stream_producer.py `
  --bootstrap kafka:9092 --patients 30 --max-hours 36 --hour-interval 2 --duplicate-every 40
```

Mong đợi:

```
Replaying 30 hold-out patients, 903 patient-hours -> kafka
  hour 0: 30 events sent
  hour 10: 332 events sent
  ...
  done: 925 events in ~77s
```

Trong lúc đó, terminal 1 in các micro-batch:

```
  batch 1: 180 scored, 8 alerts, ingest->score p50 ~17000 ms
  batch 2: 455 scored, 15 alerts, ...
```

**Ý chính:** 30 bệnh nhân hold-out, mỗi giờ ICU phát sau 2 giây; cứ 40 sự kiện có một bản bị
gửi trùng (giả lập giao hàng at-least-once của Kafka) — hệ thống phải loại bỏ chúng.

## 6. Suy luận rủi ro và cảnh báo (≈ 1 phút)

Xem cảnh báo trên topic Kafka:

```powershell
docker exec sepsis-bigdata-kafka-1 /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server localhost:9092 --topic sepsis.alerts --from-beginning --max-messages 3 --property print.key=true
```

Mong đợi, mỗi dòng một cảnh báo với `alert_id` dạng `patient:ICULOS` (chống trùng phía tiêu thụ):

```
p000060  {"alert_id":"p000060:4","patient_id":"p000060","ICULOS":4,"risk_score":0.532078,"model_version":"reference_baseline_v1",...}
```

**Ý chính:** mô hình đóng băng `reference_baseline_v1` được broadcast tới executor; cảnh báo chỉ
phát khi rủi ro **vượt ngưỡng 0,45 lần đầu**, không lặp lại mỗi giờ.

## 7. Dashboard Streamlit — terminal 3 (≈ 2 phút)

```powershell
$env:SEPSIS_SERVING_DIR = "data\lake\serving_demo"
python -m streamlit run app/streamlit_app.py
```

Mở trang **Real-time pipeline** trong thanh bên. Mong đợi sau khi producer chạy xong:
*Events scored* ≈ 903, *Patients streamed* 30, *Alerts raised* ≈ 26, *Ingest → score p50*
khoảng 15–20 giây. Chỉ ra: tab **Alerts**, tab **Incoming events** (số sự kiện theo micro-batch),
tab **Patient timeline** (đường rủi ro so với ngưỡng nét đứt).

Kiểm chứng streaming = batch (sau khi job ở terminal 1 kết thúc, ≈ 10 giây):

```powershell
python scripts/bigdata/verify_stream_vs_batch.py --label demo_check --serving-dir data/lake/serving_demo --batch-predictions .spark_tmp/cluster_predictions_holdout
```

Mong đợi: `"rows_scored_more_than_once": 0`, `"those_rows_bit_identical"` bằng
`"streamed_patient_hours"`, `"passed": true`.

## 8. Kết quả benchmark (≈ 1,5 phút)

Mở `reports/bigdata/benchmark_scaling.png` và `reports/bigdata/benchmark_summary.md`, hoặc cuộn
xuống panel **Batch pipeline evidence** của dashboard.

| Quy mô | Pandas | Spark cục bộ | Spark cụm |
|---:|---:|---:|---:|
| 1x (1,55 triệu dòng) | 368,8 s | 91,2 s (**4,0×**) | 110,9 s (3,3×) |
| 5x (7,76 triệu dòng) | 1.697,4 s | 212,8 s (**8,0×**) | 330,8 s (5,1×) |
| 20x (31 triệu dòng) | — | 568,4 s, 54.616 dòng/s | — |

**Ý chính:** Spark nhanh hơn 4–8 lần và khoảng cách tăng theo dữ liệu; Pandas tăng tuyến tính;
Spark giữ bộ nhớ ổn định khoảng 10 GiB tới 31 triệu dòng. Dữ liệu 5x/20x là bản **nhân** của kho
thật, không phải dữ liệu lâm sàng độc lập. Hold-out trên Spark tái lập chính xác AUPRC 0,114861.

---

## 9. Phương án dự phòng (khi cụm không khởi động được)

**9a. Streaming cục bộ, không Docker** (≈ 2 phút, cần JDK 17):

```powershell
python scripts/bigdata/demo_local_stream.py --patients 10 --max-hours 12 --hour-interval 2
# terminal khác:
Remove-Item Env:SEPSIS_SERVING_DIR -ErrorAction SilentlyContinue
python -m streamlit run app/streamlit_app.py
```

Mong đợi: `scored 120 events, 5 alerts ... errors=none`; dashboard hiện 120 sự kiện, 10 bệnh nhân.

**9b. Bằng chứng đã lưu** (không cần chạy gì):

| Muốn chứng minh | Mở |
|---|---|
| Kiến trúc | `docs/figures/architecture.png` |
| Batch trên cụm, executor trên worker | `reports/bigdata/spark_cluster_1x.json` → `executors` (115 + 111 task, driver 0) |
| Streaming Kafka có khởi động lại | `stream_cluster_phase1.json`, `stream_cluster_phase2.json`, `stream_vs_batch_cluster.json` (4.993/4.993) |
| Buổi diễn tập này | `demo_live.json`, `stream_vs_batch_demo_live.json` (903/903) |
| HDFS, worker, Kafka bền vững | `evidence_cluster.json` |
| Benchmark | `benchmark_summary.md`, `benchmark_scaling.png` |
| Toàn bộ lập luận | `docs/BIGDATA_FINAL_REPORT.md` |

Dashboard (mục 7) vẫn chạy được trên các tệp serving đã lưu của lần chạy cụm:
`$env:SEPSIS_SERVING_DIR = "data\lake\serving"; python -m streamlit run app/streamlit_app.py`
(4.993 sự kiện, 140 bệnh nhân, 152 cảnh báo).

## 10. Sau buổi demo

```powershell
docker compose -f docker/compose.yaml --profile streaming --profile jobs down     # giữ volume
```

Không dùng `down -v` nếu còn cần dữ liệu HDFS/Kafka.
