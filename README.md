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
streamlit run app/streamlit_app.py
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

Hệ thống cảnh báo sớm sepsis thời gian thực trên **Spark 4.1 + HDFS + Kafka**:

```
ICU events → Kafka → Spark Structured Streaming → Bronze/Silver/Gold → 415 features
           → frozen reference_baseline_v1 → alerts → Streamlit "Real-time pipeline"
```

- **Batch PySpark** (`scripts/bigdata/run_batch_pipeline.py`): Bronze → Silver → Gold → inference
  trên toàn bộ 40,336 bệnh nhân; tái lập **chính xác** metric hold-out đã đóng băng
  (AUPRC 0.114861, Utility 0.392627, sai lệch = 0).
- **Parity Pandas ↔ Spark** từng họ feature (`tests/test_spark_parity.py`, `reports/bigdata/parity_holdout.json`):
  trên toàn bộ hold-out (313,783 dòng), xác suất khớp **bitwise** (0 khác biệt); ma trận 415 chiều lệch
  đúng 5 / 130,219,945 ô, mỗi ô ≤ 2.3e-13 (1 ulp float32 ở giá trị sát 0, do thứ tự cộng dồn).
- **Streaming** (`scripts/bigdata/run_streaming.py`): state theo bệnh nhân, chống trùng, sự kiện muộn,
  khôi phục từ checkpoint; điểm streaming = điểm batch cho cùng giờ ICU.
- **Cluster Docker** (`docker/compose.yaml`): HDFS (1 NameNode + 2 DataNode), Spark standalone
  (1 master + 2 worker), Kafka KRaft.

Hướng dẫn chạy: [`docs/RUNBOOK_BIGDATA.md`](docs/RUNBOOK_BIGDATA.md) ·
Kiến trúc: [`docs/BIGDATA_ARCHITECTURE.md`](docs/BIGDATA_ARCHITECTURE.md) ·
Kết quả & benchmark: [`docs/BIGDATA_FINAL_REPORT.md`](docs/BIGDATA_FINAL_REPORT.md)

> Nguyên mẫu nghiên cứu — **không phải công cụ chẩn đoán lâm sàng**.

## Trạng thái hiện tại

- MVP prediction app với pipeline `sepsyd` (model v1 gốc đã chuyển sang XGBoost JSON).
- Pipeline `team_v1` dùng trực tiếp artifact do DAG retraining tạo.
- Đã có nguồn dữ liệu training trên Kaggle — đang chạy `reproduce/reproduce_sepsis_baseline.ipynb` để reproduce baseline.

<details>
<summary><strong>Cấu trúc project</strong></summary>

- **`original/`** — mã nguồn **inference gốc của chính tác giả** (team Sepsyd), tải từ repo chính thức `physionetchallenges/2019ChallengeEntries`. Gồm `get_sepsis_score.py` (thuật toán inference), model XGBoost đã train sẵn (`f120d4e02n8010val434.pickle.dat`), `driver.py`, paper gốc kèm theo. Lưu ý: đây **chỉ có code inference, không có code training** — tác giả không công khai phần này.
- **`app/`** — Streamlit UI upload + dự đoán sepsis (MVP).
- **`src/inference/`** — Module inference: validator, model loader, pipeline sepsyd, prediction log.
- **`artifacts/`** — Model v1 + `current_model.json` manifest.
- **`reproduce/reproduce_sepsis_baseline.ipynb`** — nơi đang thực hiện việc **reproduce lại baseline** theo mô tả thuật toán trong paper (preprocessing, feature engineering, train XGBoost, đánh giá bằng utility score chính thức của Challenge).
- **`reproduce/PublishedPaperCinC2019-423.pdf`** — bản paper gốc.
- **`DATASET_OVERVIEW.md`** — tài liệu mô tả dataset PhysioNet Challenge 2019.
- **`requirements.txt`** — dependency cho reproduce + app (numpy, pandas, scikit-learn, xgboost, streamlit, pytest).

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
