# AIO-Microwave-Sepsis

> Dự án: Dự đoán sớm sepsis từ dữ liệu lâm sàng ICU.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/streamlit-app-ff4b4b)
![XGBoost](https://img.shields.io/badge/model-XGBoost-informational)

<p align="center">
  <a href="https://youtu.be/VaMVOEhL26Y">
    <img src="https://img.youtube.com/vi/VaMVOEhL26Y/maxresdefault.jpg" width="720" alt="Demo video">
  </a>
</p>

## Tính năng chính

- **Streamlit app**: upload `.psv`/`.csv`, dự đoán nguy cơ sepsis theo thời gian thực.
- **Tường thuật LLM tự động**: sau khi predict, app tự gọi Gemini để diễn giải kết quả bằng tiếng Việt.
- **Model gốc Sepsyd** đã chuyển từ pickle XGBoost 0.90 sang XGBoost JSON portable, chạy được trên XGBoost hiện đại.
- **Airflow retraining pipeline**: tự động train, đánh giá và promote model mới (pipeline `team_v1`) mà không cần sửa code app.
- **Đang reproduce baseline** theo đúng mô tả thuật toán trong paper gốc (xem `reproduce/`).

## Quickstart

```bash
pip install -r requirements.txt
python scripts/bootstrap_artifacts.py   # tạo artifacts/models/v1 + current_model.json
python -m streamlit run app/streamlit_app.py
```

Upload file `.psv`/`.csv`, hoặc chọn file mẫu trong `app/sample_data/`, rồi nhấn **Run Prediction**.

![Kết quả dự đoán](assets/prediction-result.png)

### Tường thuật LLM

Cấu hình key một lần trong `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your-key"   # https://aistudio.google.com/apikey
```

Không có key hợp lệ → tự dùng template nội bộ, không cần cấu hình gì thêm trên UI. LLM trả lời bằng **tiếng Anh**.

![Tường thuật LLM](assets/llm-narrative.png)

## Dataset

**Nguồn chuẩn:** PhysioNet/Computing in Cardiology Challenge 2019 —
DOI [`10.13026/v64v-d857`](https://doi.org/10.13026/v64v-d857) ·
<https://physionet.org/content/challenge-2019/1.0.0/>

Dữ liệu thuộc **ODC Open Database License (ODbL) v1.0**; phải chấp nhận điều khoản
trên PhysioNet trước khi tải. Trích dẫn bắt buộc và danh sách artifact trong repo
này được dẫn xuất từ dataset đó: xem [`NOTICE`](NOTICE).

> Mirror Kaggle (`nguyenhoangthaotrinh/sepsyd-data`) chỉ là **bản sao tiện dụng**,
> không phải nguồn chuẩn. Khi hai bên khác nhau, PhysioNet là đúng.

### Lấy dataset và dựng lại `holdout_v1`

Repo **không** chứa corpus đầy đủ, và cũng **không** chứa file phân chia
`artifacts/splits/holdout_v1_patients.csv` — file đó có một dòng cho mỗi bệnh nhân
trong 40,336 bệnh nhân, kèm nhãn lâm sàng, nên không được tái phân phối ở đây.
Dựng lại tại máy:

```bash
# 1. Tải corpus chính thức (cần tài khoản PhysioNet + chấp nhận điều khoản)
pwsh scripts/download_physionet_data.ps1

# 2. Kiểm tra toàn vẹn (40,336 file, 1,552,210 patient-hours)
python scripts/validate_physionet_dataset.py

# 3. Dựng lại split đã đóng băng — tất định từ seed 42
python scripts/create_frozen_holdout.py

# 4. Chứng minh khớp digest đã ghi trong artifacts/splits/holdout_v1.json
python scripts/create_frozen_holdout.py --verify
```

`artifacts/splits/holdout_v1.json` **có** trong repo và giữ `seed`, chiến lược phân
tầng, cùng `assignment_sha256`. Nhờ vậy bất kỳ ai cũng chứng minh được họ dựng ra
**đúng** split đã dùng cho [`docs/REFERENCE_BASELINE_V1.md`](docs/REFERENCE_BASELINE_V1.md).

Chi tiết features, format file, cách chấm utility score:
[`docs/DATASET_OVERVIEW.md`](docs/DATASET_OVERVIEW.md).

## Big Data pipeline (Phase 1)

Hệ thống cảnh báo sớm nhiễm khuẩn huyết thời gian thực trên **Kafka + HDFS + Spark 4.1
(batch và Structured Streaming)**, đóng gói bằng Docker Compose.

![Kiến trúc](docs/figures/architecture.png)

| Thành phần | Kết quả đo được (bằng chứng trong `reports/bigdata/`) |
|---|---|
| Batch PySpark Bronze → Silver → Gold → suy luận, 40.336 bệnh nhân | 359,7 s cục bộ · 444,0 s trên cụm 2 worker; tái lập **chính xác** chỉ số hold-out đóng băng (AUPRC 0,114861, Utility 0,392627) |
| Parity Pandas ↔ Spark trên toàn hold-out (313.783 giờ) | xác suất khác nhau **0**; ma trận 415 chiều lệch 5 / 130.219.945 ô, mỗi ô ≤ 2,3e-13 |
| Kafka → Structured Streaming trên cụm, có dừng và khởi động lại | 4.993 / 4.993 giờ trùng từng bit với batch, 0 giờ bị chấm hai lần |
| Mở rộng 1x → 20x (dữ liệu nhân bản) | Spark nhanh hơn Pandas **4,0×** (1x) và **8,0×** (5x); 31 triệu dòng trong 568 s |
| HDFS small files | 40.336 tệp nhỏ chậm hơn **177×** so với một tệp cùng dung lượng |

### Khởi động nhanh

Yêu cầu: Python 3.11+ (`pip install -r requirements.txt`), **JDK 17+** (`JAVA_HOME`), Docker
Desktop, kho PhysioNet trong `data/raw/` và mô hình đóng băng
`artifacts/models/reference_baseline_v1/` (xem mục *Dataset*).

```bash
# 1. Batch PySpark cục bộ, không cần Docker (~6 phút)
python scripts/bigdata/run_batch_pipeline.py --label spark_local_1x

# 2. Streaming cục bộ + dashboard, không cần Docker (~2 phút)
python scripts/bigdata/demo_local_stream.py --patients 10 --max-hours 12 --hour-interval 2
python -m streamlit run app/streamlit_app.py                       # trang "Real-time pipeline"

# 3. Cụm HDFS + Spark + Kafka
docker compose -f docker/compose.yaml build             # lần đầu ~10 phút
docker compose -f docker/compose.yaml --profile streaming up -d
python scripts/bigdata/demo_preflight.py --create-topics

# 4. Kiểm thử
pytest tests/                                            # 193 passed, 3 skipped (30/11/2026; 3 test DAG cần Airflow SDK)
```

Tài liệu: [báo cáo cuối kỳ](docs/BIGDATA_FINAL_REPORT.md) ·
[kịch bản demo 5–10 phút](docs/DEMO_BIGDATA.md) ·
[runbook](docs/RUNBOOK_BIGDATA.md) ·
[kiến trúc chi tiết](docs/BIGDATA_ARCHITECTURE.md) ·
[nguồn gốc dữ liệu](docs/DATA_PROVENANCE.md) · [NOTICE](NOTICE)

> Nguyên mẫu nghiên cứu — **không phải công cụ chẩn đoán lâm sàng**.

## Phase 2 — MLOps (6 thuật toán, MLflow, nhãn trễ, retraining)

![Kiến trúc Phase 2](docs/figures/architecture_phase2.png)

| Thành phần | Kết quả đo được (`reports/phase2/`) |
|---|---|
| Gold `features_p2` trên HDFS, preprocessor fit chỉ trên bệnh nhân train | 1.552.210 dòng, 398,8 s trên cụm |
| 6 thuật toán (LR, DT, RF, XGBoost, LightGBM, CatBoost), snapshot từ HDFS Gold | champion ban đầu XGBoost (AUPRC promotion 0,0969) |
| MLflow Tracking + Registry `sepsis_prediction_model` | v1 XGBoost → v2 CatBoost (promote tự động ở cycle1) |
| Hold-out (một lần, sau khi chọn) | XGBoost v1: AUPRC 0,1080 — **thấp hơn** Phase 1 (0,1149), train trên 5.000 thay vì 32.269 bệnh nhân |
| Streaming với champion ghim version | 9.429/9.429 (v1) và 1.436/1.436 (v2) giờ trùng từng bit với batch; demo cuối 30/11 (v2): 1.464 sự kiện → 1.436 giờ, 31 cảnh báo tới `sepsis.alerts` |
| Nhãn trễ `icu.outcomes` → Airflow retraining | cycle1 promote; cycle2 bỏ qua có ghi bằng chứng (`trigger: airflow`); rollback 2→1→2 |
| Định danh model | `bundle_sha256` = hash tên + nội dung file (tất định) |

Kiến trúc lưu trữ: **Data Lake** HDFS + Parquet theo Medallion (Bronze/Silver/Gold). Tổng hợp lần kiểm
chứng cuối: [`reports/phase2/final_stabilization.json`](reports/phase2/final_stabilization.json).

```bash
python scripts/phase2/start_mlflow.py   # hoặc: docker compose -f docker/compose.yaml --profile mlops up -d mlflow
python scripts/phase2/train_models.py --snapshot cycle0 --cycle cycle0
```

Tài liệu: [báo cáo Phase 2](docs/PHASE2_IMPLEMENTATION_REPORT.md) ·
[kiến trúc](docs/FINAL_SYSTEM_ARCHITECTURE.md) · [demo](docs/FINAL_DEMO_GUIDE.md) ·
[bằng chứng](docs/FINAL_REPORT_EVIDENCE.md) · [hạn chế](docs/FINAL_LIMITATIONS.md)

## Trạng thái hiện tại

- **Đóng băng mã cho bài nộp cuối kỳ** (branch `phase2-bigdata-mlops`): Phase 1 (Big Data) và Phase 2
  (MLOps) đã hiện thực và kiểm chứng trên cụm; hạn chế còn lại ở [`docs/FINAL_LIMITATIONS.md`](docs/FINAL_LIMITATIONS.md).
- Champion hiện tại trong MLflow: `sepsis_prediction_model` **v2 (CatBoost)**; `previous_champion` = v1 (XGBoost).
- App dự đoán từng bệnh nhân (*Patient prediction*, *Unit watchlist*) vẫn dùng model Sepsyd v1 gốc
  (XGBoost JSON) — tách biệt với champion của pipeline streaming. Pipeline `team_v1` dùng artifact do
  DAG retraining cũ (`sepsis_retraining`) tạo.

<details>
<summary><strong>Cấu trúc project</strong></summary>

- **`vendor/sepsyd_original/`** — mã nguồn **inference gốc của team Sepsyd**, tải từ repo chính thức `physionetchallenges/2019ChallengeEntries` (`get_sepsis_score.py`, `driver.py`, paper). Chỉ có code inference, không có code training. File pickle gốc không được commit.
- **`app/`** — Streamlit: *Patient prediction*, *Unit watchlist* (Sepsyd v1), *Model monitoring*, *Real-time pipeline* (streaming), *Model management* (Phase 2).
- **`src/inference/`** — inference đơn bệnh nhân cho app (validator, loader, pipeline sepsyd/team_v1).
- **`src/pipelines/`** — pipeline Pandas tham chiếu (đã đóng băng) + khung retraining Airflow cũ.
- **`src/bigdata/`** — Phase 1: PySpark Bronze/Silver/Gold, đặc trưng window, suy luận phân tán, Structured Streaming.
- **`src/phase2/`** — Phase 2: split mô phỏng, snapshot từ HDFS Gold, 6 thuật toán, MLflow registry, nhãn trễ, retraining.
- **`scripts/bigdata/`, `scripts/phase2/`** — các job chạy được (batch, streaming, producer, train, retrain, rollback).
- **`dags/`** — Airflow DAG: `sepsis_retraining` (cũ) và `sepsis_phase2_retraining`.
- **`docker/compose.yaml`** — HDFS + Spark standalone + Kafka (profile `streaming`) + MLflow, Airflow (profile `mlops`).
- **`artifacts/`** — `models/v1` (Sepsyd), `models/reference_baseline_v1` (Phase 1), `current_model.json`.
- **`notebooks/reproduction/`** — notebook reproduce baseline + paper `PublishedPaperCinC2019-423.pdf`.
- **`docs/`** — báo cáo, kiến trúc, runbook, demo (`FINAL_*` cho Phase 2); **`reports/`** — số liệu đo đạc tổng hợp.

</details>

<details>
<summary><strong>Airflow retraining</strong></summary>

Khung retraining production nằm trong `src/pipelines/`, DAG tại `dags/sepsis_retraining_dag.py` và cấu hình tại `configs/retraining.yaml`.

Chuẩn bị asset trước khi chạy:

1. Đặt toàn bộ file `.psv` trực tiếp vào `data/raw/`.
2. Đặt batch mới cần retrain vào `data/incoming/`.
3. Cài dependency bằng `pip install -r requirements.txt`, cấu hình `PYTHONPATH` trỏ tới project root rồi khởi động Airflow.

DAG tạo lại train/test split theo patient ở mỗi lần retrain và lưu split metadata trong thư mục run. Sau mỗi lần retrain thành công, candidate được đăng ký và luôn thay thế model hiện tại trong `current_model.json`, không qua bước so sánh performance với model cũ.

Ứng dụng và DAG dùng chung `artifacts/current_model.json`. Trước lần retrain đầu, manifest trỏ tới pipeline `sepsyd`; sau khi promote, DAG atomically chuyển manifest sang pipeline `team_v1` và giao diện tự reload ở lần dự đoán tiếp theo.

</details>

<details>
<summary><strong>Testing</strong></summary>

```bash
python -m pip install -r requirements.txt
pytest tests/ -v
```

Test suite kiểm tra DAG import/topology trên Airflow 3, batch detection và Bronze ingestion, data quality gate, lookback theo từng bệnh nhân, performance gate, dataset registry và model promotion. Test không chạy huấn luyện XGBoost hoàn chỉnh nên có thể chạy nhanh trong quá trình phát triển.

</details>

## Phân công thực hiện

| Vị trí | Phụ trách báo cáo | Deliverable kỹ thuật | Definition of Done |
|---|---|---|---|
| Leader | Mục 1, 2, 4, 8, 9; review toàn bộ | Scope, architecture, risk register, release plan, tích hợp các nhánh | Các thuật ngữ/metric/version nhất quán; không merge khi gate fail |
| Data | Mục 3.1 | Data contract, ingestion, EDA, split manifest, preprocessing/feature package | Schema + leakage tests pass; data card và snapshot hash đầy đủ |
| Model | Mục 3.2 và phần model trong Mục 5 | Baseline, XGBoost, tuning, calibration, threshold, SHAP, model card | Reproducible run; evaluation artifact; không chạm test trước khi freeze |
| QA/QC | Mục 6.1, 7 | Streamlit UI, timeline/explanation, error handling, audit hooks | Contract/UI tests pass; demo đủ valid/invalid/low-quality cases |
| Pipeline | Mục 6.2 | Monitoring, retrain orchestration, registry, champion–candidate gate, canary/rollback | Dry-run và rollback drill pass; artifact/version lineage đầy đủ |
| Cả nhóm | Review chéo và demo | README, video, presentation, incident drill | Hai người review mỗi PR có ảnh hưởng data/model/safety |

## Giấy phép & nguồn gốc

Ba thứ tách biệt, đừng gộp làm một. Chi tiết đầy đủ ở [`NOTICE`](NOTICE).

| | Tình trạng |
|---|---|
| **Mã nguồn của dự án** | **Chưa chọn giấy phép.** Mặc định bản quyền, do các thành viên đóng góp cùng nắm giữ. Nghĩa là hiện **chưa ai được cấp quyền tái sử dụng**. Chọn giấy phép cần sự đồng ý của tất cả người đóng góp. |
| **Dữ liệu** | PhysioNet/CinC Challenge 2019 — DOI [`10.13026/v64v-d857`](https://doi.org/10.13026/v64v-d857), **ODbL v1.0** (yêu cầu ghi công + share-alike). Artifact dẫn xuất trong repo này theo cùng điều khoản ODbL. Trích dẫn bắt buộc: xem `NOTICE` mục 1. Repo **không** tái phân phối corpus. |
| **Code bên thứ ba (Sepsyd)** | `vendor/sepsyd_original/` lấy từ `physionetchallenges/2019ChallengeEntries`. `LICENSE.txt` ở đó là **BSD 2-Clause, Copyright (c) 2019 PhysioNet** — nhưng nó phủ **khung code mẫu của PhysioNet**, không phải trọng số model hay phần logic riêng của team Sepsyd. |
| ⚠️ **Chưa xác lập quyền tái phân phối** | Hai file PDF hội nghị (`vendor/sepsyd_original/Sepsyd_original_paper.pdf`, `notebooks/reproduction/PublishedPaperCinC2019-423.pdf`) và trọng số Sepsyd đã chuyển định dạng (`artifacts/models/v1/model.json`). Đang chờ xử lý — xem `NOTICE` mục 4. |
