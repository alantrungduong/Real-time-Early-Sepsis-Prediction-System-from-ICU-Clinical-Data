# Kiến trúc hệ thống cuối cùng (Phase 1 + Phase 2)

> Nguyên mẫu nghiên cứu phục vụ môn Big Data — **không phải công cụ chẩn đoán lâm sàng.**
> Trạng thái từng thành phần (đã hiện thực và kiểm chứng / hiện thực nhưng chưa kiểm chứng đầy đủ /
> hoãn) được ghi ở mục 4 và trong [`FINAL_REPORT_EVIDENCE.md`](FINAL_REPORT_EVIDENCE.md).

## 1. Sơ đồ tổng thể

Hình cho báo cáo: [`docs/figures/architecture_phase2.png`](figures/architecture_phase2.png)
(sinh bằng `python scripts/phase2/draw_architecture_p2.py`). Kiến trúc lưu trữ là **Data Lake** HDFS +
Parquet theo Medallion (Bronze/Silver/Gold); không dùng Lakehouse.

```mermaid
flowchart LR
  subgraph SRC[Nguồn dữ liệu]
    PSV[PhysioNet 2019<br/>40.336 tệp PSV]
    REPLAY[Replay producer<br/>cohort replay_w1/w2<br/>đồng hồ mô phỏng]
  end
  subgraph HDFS[HDFS 1 NameNode + 2 DataNode, replication 2]
    BR[Bronze<br/>physionet_raw]
    SI[Silver<br/>patient_hours]
    G1[Gold features_v1<br/>preprocessor Phase 1]
    G2[Gold features_p2<br/>preprocessor fit trên train]
    P2[Gold predictions_p2]
    ST[Bronze/Silver/Gold stream<br/>stream_events, stream_scores, stream_alerts]
  end
  subgraph SPARK[Spark 4.1 standalone: 1 master + 2 worker]
    ETL[Batch ETL + 415 đặc trưng<br/>window functions]
    BATCH[Batch inference<br/>mapInPandas + broadcast bundle]
    SSS[Structured Streaming<br/>applyInPandasWithState<br/>READY trước khi phát]
  end
  subgraph KAFKA[Kafka KRaft]
    VIT[(icu.vitals<br/>không có nhãn)]
    OUT[(icu.outcomes<br/>nhãn trễ)]
    ALR[(sepsis.alerts)]
  end
  subgraph MLOPS[MLOps]
    SNAP[Snapshot huấn luyện<br/>Parquet, bất biến]
    TRAIN[6 thuật toán<br/>LR, DT, RF, XGB, LGBM, CatBoost]
    MLF[MLflow Tracking<br/>+ Model Registry<br/>@champion / @previous_champion / @challenger]
    LEDGER[Outcome ledger<br/>cổng nhãn trễ]
    AF[Airflow DAG<br/>sepsis_phase2_retraining]
  end
  UI[Streamlit<br/>Real-time pipeline<br/>Model management]

  PSV --> BR --> SI --> ETL --> G1 & G2
  G2 --> SNAP --> TRAIN --> MLF
  MLF -- pin 1 version khi khởi động --> SSS
  MLF --> BATCH
  G2 --> BATCH --> P2
  REPLAY --> VIT --> SSS --> ALR
  SSS --> ST
  SSS -- bản sao phục vụ trên host --> UI
  REPLAY --> OUT --> LEDGER --> AF
  AF --> SNAP
  AF -- champion–challenger --> MLF
  MLF --> UI
```

## 2. Hai luồng chính

**Luồng batch/offline.** Tệp PSV → HDFS landing → Bronze (giữ chuỗi gốc + lineage) → Silver (kiểu số,
`NaN`→`NULL`, kiểm định khoá) → Gold (415 đặc trưng = 83 cột × 5 giờ lookback, tính bằng
`Window.partitionBy(patient_id).orderBy(ICULOS)`). Phase 2 dựng thêm `gold/features_p2` với
preprocessor được fit **chỉ trên bệnh nhân train**, rồi export snapshot Parquet cho huấn luyện.

**Luồng streaming/online.** Producer phát lại dữ liệu lịch sử của cohort replay lên `icu.vitals`
(không kèm nhãn) → Spark Structured Streaming giữ trạng thái theo bệnh nhân, chống trùng, xử lý
đến muộn, tính lại đặc trưng trên toàn bộ lịch sử → model champion (một version cố định) → điểm
rủi ro, cảnh báo theo chuyển trạng thái → `sepsis.alerts` + Parquet phục vụ dashboard.

**Vòng MLOps.** Nhãn chỉ được phát lên `icu.outcomes` sau khi episode ICU kết thúc + độ trễ cấu
hình → ledger kiểm định → Airflow (hoặc CLI) dựng snapshot mới (đặc trưng từ HDFS Gold + nhãn từ
ledger) → huấn luyện lại → so sánh champion–challenger trên cùng cohort promotion → promote hoặc
giữ nguyên → streaming dùng version mới **chỉ khi được khởi động lại**.

## 3. Thiết kế dữ liệu Phase 2 (chống rò rỉ)

| Cohort | Bệnh nhân | Dùng cho | Không bao giờ dùng cho |
|---|---:|---|---|
| holdout (= holdout_v1) | 8.067 | đánh giá cuối, **một lần**, sau khi chọn champion | fit, tuning, ngưỡng, retraining, promotion |
| train | 18.152 (tập con tất định 5.000 dùng để huấn luyện) | fit model, fit preprocessor (4.000) | — |
| calibration | 3.027 | chọn ngưỡng theo Utility; early stopping của boosting | chọn champion |
| promotion | 3.026 | chọn champion, so sánh champion–challenger | fit, ngưỡng |
| replay_w1 / replay_w2 | 4.032 / 4.032 | phát lại qua Kafka; nhãn đến trễ → snapshot retraining | — |

Phân tầng theo (bệnh viện, từng bị sepsis), seed cố định, kiểm tra SHA-256 khi nạp
(`src/phase2/splits.py`). Cùng một bệnh nhân không thể nằm ở hai cohort.

## 4. Thành phần và trạng thái

| Thành phần | Công nghệ | Trạng thái |
|---|---|---|
| Lưu trữ phân tán | HDFS 3.4.1 (Docker) | Hiện thực + kiểm chứng (Phase 1; Phase 2 ghi `features_p2`) |
| Batch ETL + đặc trưng | PySpark 4.1.3 trên cụm | Hiện thực + kiểm chứng |
| Hàng đợi | Kafka 3.9.1 KRaft: `icu.vitals`, `icu.outcomes`, `sepsis.alerts` | Hiện thực + kiểm chứng (offset 30/11: +1.464 / +40 / +31) |
| Xử lý luồng | Spark Structured Streaming | Hiện thực + kiểm chứng (1.436/1.436 = batch, 30/11) |
| Huấn luyện 6 model | scikit-learn, XGBoost, LightGBM, CatBoost — **đơn máy, native** | Hiện thực + kiểm chứng (cycle0, cycle1) |
| Tracking + Registry | MLflow 3.11 (SQLite + artifact store cục bộ) | Hiện thực + kiểm chứng; champion = v2 CatBoost |
| Retraining tự động | Airflow 3.2.2 DAG (`airflow dags test`) + cùng hàm Python chạy bằng CLI | Hiện thực + kiểm chứng (promote cycle1; bỏ qua cycle2, `trigger: airflow`). Chưa chạy qua scheduler |
| Dashboard | Streamlit | Hiện thực + kiểm chứng (AppTest 6 trang, 0 exception) |
| Prometheus / Grafana / drift / CI/CD mở rộng / Lakehouse | — | **Ngoài phạm vi** (quyết định phạm vi cuối) |

## 5. Quyết định thiết kế quan trọng

* **Huấn luyện đơn máy, dữ liệu từ HDFS.** Snapshot được Spark đọc từ HDFS Gold và export ra
  Parquet; 6 thuật toán dùng bản native. Không dùng Spark MLlib vì (i) model MLlib không gọi được
  bên trong hàm trạng thái Python của streaming nếu không có adapter riêng, (ii) RAM máy chỉ còn
  vài GB trống. Báo cáo **không** gọi đây là huấn luyện phân tán.
* **Một hợp đồng phục vụ chung** (`src/phase2/serving.py`): mọi model là một *bundle* gồm model +
  preprocessor + thứ tự 415 đặc trưng + ngưỡng. Batch, streaming, đánh giá và dashboard đều đi qua
  cùng lớp `SepsisModel`, nên xác suất và quy tắc `>=` ngưỡng giống nhau ở mọi nơi.
* **Ghim version khi khởi động.** Streaming phân giải `models:/sepsis_prediction_model@champion` thành
  một version cụ thể, kiểm tra hợp đồng, smoke test, broadcast một lần; không bao giờ tải lại model
  giữa chừng. `deployed_model.json` tách biệt "version đăng ký" với "version đang chạy".
* **Nhãn không đi chung luồng sinh hiệu.** `SepsisLabel` của PhysioNet được dịch sớm 6 giờ so với
  thời điểm sepsis, nên gửi kèm theo từng giờ sẽ làm lộ tương lai. Nhãn đi riêng trên `icu.outcomes`.
* **Bốn khái niệm thời gian:** `ICULOS` (chỉ số giờ ICU), `sim_event_time` (đồng hồ **mô phỏng**,
  gốc 2026‑01‑01), thời điểm Kafka nhận (`ingest_ts_ms`), thời điểm chấm (`scored_at_ms`).
