# Báo cáo cuối kỳ — Pipeline Big Data thời gian thực cho cảnh báo sớm nhiễm khuẩn huyết từ luồng dữ liệu bệnh nhân ICU

> **Nguyên mẫu nghiên cứu — không phải công cụ chẩn đoán lâm sàng.** Mọi điểm rủi ro trong
> báo cáo được sinh từ một mô hình huấn luyện trên dữ liệu hồi cứu PhysioNet/CinC 2019 và được
> phát lại như một luồng dữ liệu giường bệnh mô phỏng.

Mọi con số trong báo cáo đều được đọc từ một tệp đo đạc trong [`reports/bigdata/`](../reports/bigdata/).
Phụ lục A liệt kê từng nhận định và tệp bằng chứng tương ứng. Bảng hiệu năng được sinh tự động
từ các tệp JSON bởi `scripts/bigdata/summarize_benchmarks.py`, không nhập tay. Con số duy nhất
được ngoại suy (thời gian Pandas ở quy mô 20x, mục 6.3) được ghi rõ là ngoại suy.

Tài liệu liên quan: kiến trúc chi tiết [`BIGDATA_ARCHITECTURE.md`](BIGDATA_ARCHITECTURE.md) ·
hướng dẫn vận hành [`RUNBOOK_BIGDATA.md`](RUNBOOK_BIGDATA.md) · kịch bản demo
[`DEMO_BIGDATA.md`](DEMO_BIGDATA.md) · mốc chuẩn đóng băng
[`REFERENCE_BASELINE_V1.md`](REFERENCE_BASELINE_V1.md).

---

## Tóm tắt

Đề tài xây dựng một pipeline Big Data hoàn chỉnh cho bài toán cảnh báo sớm nhiễm khuẩn huyết
(sepsis) từ dữ liệu sinh hiệu và xét nghiệm theo giờ của bệnh nhân hồi sức tích cực (ICU).
Hệ thống gồm hai luồng dùng chung một tầng lưu trữ và một mô hình đã đóng băng:
(i) **luồng batch** trên **Apache Spark 4.1** đọc 40.336 tệp bệnh nhân từ **HDFS** qua kiến trúc
Medallion Bronze → Silver → Gold, tính 415 đặc trưng theo thời gian bằng window function và suy
luận phân tán; (ii) **luồng streaming** nhận sự kiện từng giờ ICU qua **Apache Kafka**, xử lý
bằng **Spark Structured Streaming** với trạng thái riêng cho từng bệnh nhân, sinh điểm rủi ro và
cảnh báo, rồi hiển thị trên dashboard **Streamlit**. Toàn bộ hạ tầng (HDFS 1 NameNode + 2
DataNode, Spark standalone 1 master + 2 worker, Kafka KRaft) được đóng gói bằng Docker Compose.

Về tính đúng đắn, bản port PySpark tái lập **chính xác tuyệt đối** các chỉ số trên tập hold-out
đã đóng băng khi chạy cục bộ (AUROC 0,828629; AUPRC 0,114861; Utility 0,392627; sai lệch bằng 0),
và cho xác suất trùng khớp từng bit với phiên bản Pandas gốc trên toàn bộ 313.783 giờ hold-out.
Luồng streaming cho điểm rủi ro trùng khớp từng bit với luồng batch trên 4.993 giờ bệnh nhân, kể
cả khi tác vụ bị dừng và khởi động lại từ checkpoint. Về hiệu năng, trên cùng một máy và cùng
khối lượng công việc, Spark nhanh hơn pipeline Pandas gốc **4,0 lần** ở quy mô 1x và **8,0 lần**
ở quy mô 5x; throughput của Spark tăng từ 17.026 lên 54.616 dòng/giây khi dữ liệu tăng 20 lần
(31 triệu dòng), trong khi bộ nhớ dừng ở khoảng 10 GiB. Thí nghiệm cũng định lượng được bài toán
"small files" của HDFS: nạp 40.336 tệp nhỏ chậm hơn **177 lần** so với nạp cùng dung lượng dưới
dạng một tệp.

---

## 1. Giới thiệu

### 1.1 Bối cảnh và động lực

Nhiễm khuẩn huyết là một trong những nguyên nhân tử vong hàng đầu tại ICU, và mỗi giờ chậm trễ
trong điều trị làm tăng nguy cơ tử vong. Dữ liệu ICU có ba tính chất khiến nó là bài toán Big
Data điển hình:

* **Velocity:** mỗi bệnh nhân sinh một bản ghi sinh hiệu/xét nghiệm mỗi giờ, liên tục, đồng thời
  trên nhiều giường. Cảnh báo chỉ có giá trị nếu được tính ngay khi giờ mới đến.
* **Volume theo số đối tượng:** kho dữ liệu PhysioNet 2019 có 40.336 bệnh nhân và 1.552.210 giờ
  ICU; một hệ thống thật cộng dồn dữ liệu này qua nhiều năm và nhiều bệnh viện.
* **Tính trạng thái theo thời gian:** đặc trưng dự báo (trung bình trượt 6 giờ, độ dốc xu hướng,
  giá trị lớn nhất kể từ khi nhập viện…) phụ thuộc vào toàn bộ lịch sử của từng bệnh nhân, nên
  xử lý phải được phân vùng theo bệnh nhân và có trạng thái.

Pipeline gốc của nhóm (giai đoạn trước) là một chương trình Pandas đơn máy: chạy đúng nhưng mất
khoảng 7 giờ cho quy trình huấn luyện đầy đủ, trong đó phần lớn thời gian nằm ở tính đặc trưng.
Đề tài này chuyển phần xử lý dữ liệu sang hệ sinh thái Big Data **mà không thay đổi những gì
pipeline tính ra**.

### 1.2 Mục tiêu

1. Xây dựng pipeline batch PySpark với các vùng Bronze/Silver/Gold trên HDFS.
2. Chứng minh tính tương đương (parity) giữa Pandas và PySpark theo từng họ biến đổi.
3. Tích hợp mô hình đã đóng băng vào suy luận phân tán, đánh giá trên tập hold-out cố định mà
   không tinh chỉnh.
4. Xây dựng luồng streaming Kafka → Spark Structured Streaming → cảnh báo → dashboard.
5. Đo đạc hiệu năng và khả năng mở rộng ở các quy mô 1x/5x/10x/20x một cách công bằng.

### 1.3 Phạm vi và những điều đề tài *không* làm

Đề tài **không huấn luyện lại mô hình**, không tinh chỉnh ngưỡng, không thăng hạng (promote) mô
hình mới. Mô hình `reference_baseline_v1` (XGBoost, 415 đặc trưng, ngưỡng 0,45) được dùng
nguyên trạng. Đóng góp của đề tài nằm ở tầng dữ liệu và hạ tầng xử lý, không nằm ở mô hình học
máy.

---

## 2. Dữ liệu

### 2.1 Nguồn, giấy phép và nguồn gốc

| Thuộc tính | Giá trị |
|---|---|
| Nguồn chuẩn | PhysioNet/Computing in Cardiology Challenge 2019, phiên bản 1.0.0 |
| DOI | `10.13026/v64v-d857` |
| Giấy phép | ODC Open Database License (ODbL) v1.0 — yêu cầu ghi công và share-alike cho cơ sở dữ liệu phái sinh |
| Truy cập | phải chấp nhận điều khoản trên PhysioNet; repo **không** tái phân phối dữ liệu |
| Quy mô | 40.336 bệnh nhân (Set A: 20.336, Set B: 20.000) · 1.552.210 giờ ICU · 243,2 MiB |
| Định dạng | mỗi bệnh nhân một tệp `.psv` (phân cách `|`), 40 cột lâm sàng + `SepsisLabel` |

Trích dẫn bắt buộc, danh sách các tệp phái sinh trong repo, và các điểm chưa xác lập quyền tái
phân phối (hai tệp PDF bài báo và trọng số mô hình Sepsyd) được ghi đầy đủ trong
[`NOTICE`](../NOTICE) và [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md). Mã nguồn của dự án hiện
**chưa được gắn giấy phép**, vì quyền sở hữu thuộc chung các thành viên đóng góp.

**Bảo vệ dữ liệu bệnh nhân.** Không tệp dữ liệu cấp bệnh nhân nào do giai đoạn này sinh ra được
commit: `.gitignore` chặn toàn bộ `data/lake/`, đầu vào streaming (`*.jsonl`) và bảng phân chia
`holdout_v1_patients.csv`. Các báo cáo trong `reports/bigdata/` chỉ chứa số liệu tổng hợp; đã
kiểm tra không có mã bệnh nhân nào (mục 9).

### 2.2 Đặc điểm ảnh hưởng tới thiết kế

* **Tỷ lệ thiếu rất cao:** 26 trên 40 cột lâm sàng thiếu ở hơn 90% số giờ trên toàn kho (ví dụ
  `Bilirubin_direct` 99,8%, `Fibrinogen` 99,3%, `EtCO2` 96,3%; ngay cả `Temp` cũng thiếu 66,2%). Mọi phép tổng hợp phải bỏ qua giá trị thiếu đúng như
  Pandas, và Spark phải phân biệt `NaN` với `NULL` (mục 4.1).
* **Nhiều tệp rất nhỏ:** trung bình khoảng 6,3 KB/tệp, nhỏ hơn hàng nghìn lần kích thước block
  HDFS (128 MB) — nguồn gốc của bài toán small files (mục 6.5).
* **`ICULOS` là chỉ số giờ trong ICU**, không phải mốc thời gian đồng hồ; nó định nghĩa thứ tự
  sự kiện của một bệnh nhân nhưng không thể dùng làm event time (mục 4.3).

### 2.3 Phân chia dữ liệu

Phân chia `holdout_v1` (20% bệnh nhân, phân tầng theo bệnh viện và tình trạng sepsis, seed 42)
được đóng băng từ giai đoạn trước và được kiểm tra bằng mã băm SHA-256
(`5d9acaa6…`) mỗi lần nạp. Tập hold-out gồm 8.067 bệnh nhân / 313.783 giờ; chưa từng được dùng
để chọn mô hình hay ngưỡng.

---

## 3. Kiến trúc hệ thống

![Kiến trúc hệ thống](figures/architecture.png)

*Hình 1. Kiến trúc tổng thể. Hình được sinh bởi `scripts/bigdata/draw_architecture.py`.*

### 3.1 Các tầng

| Tầng | Công nghệ | Vai trò |
|---|---|---|
| Lưu trữ phân tán | HDFS 3.4.1 — 1 NameNode, 2 DataNode, replication 2 | landing zone, Bronze/Silver/Gold, checkpoint streaming |
| Hàng đợi sự kiện | Kafka 3.9.1 (KRaft) — topic `icu.vitals` (4 partition, khoá theo bệnh nhân), `sepsis.alerts` | tách nguồn phát với bộ xử lý, giao hàng at-least-once |
| Xử lý batch | Spark 4.1.3 standalone — 1 master, 2 worker × 2 core × 2 GB | ETL Medallion, 415 đặc trưng, suy luận phân tán |
| Xử lý luồng | Spark Structured Streaming, `applyInPandasWithState` | trạng thái theo bệnh nhân, chống trùng, cảnh báo |
| Phục vụ | Parquet theo micro-batch + Streamlit | dashboard thời gian thực |
| Triển khai | Docker Compose, một image Spark dùng chung cho mọi vai trò | tái lập môi trường |

Cùng một mã nguồn chạy được ở hai chế độ, chọn bằng biến môi trường `SPARK_MASTER` và
`SEPSIS_LAKE_ROOT`: cục bộ (`local[*]`, hệ tệp cục bộ) và cụm (`spark://spark-master:7077`, HDFS).

### 3.2 Các vùng dữ liệu (Medallion)

| Vùng | Bộ dữ liệu | Nội dung | Dung lượng (cục bộ) |
|---|---|---|---:|
| Landing | `/sepsis/landing/physionet` | tệp gốc, nguyên trạng | 243,2 MiB |
| Bronze | `bronze/physionet_raw` | mọi giá trị giữ ở dạng **chuỗi** như trong tệp + lineage (tệp nguồn, thứ tự dòng, lô nạp) | 28,5 MiB |
| Silver | `silver/patient_hours` | kiểu số, `NaN`→`NULL`, nguồn A/B, nhãn phân chia; kiểm định hợp đồng dữ liệu | 17,0 MiB |
| Gold | `gold/features_v1` | khoá, nhãn, vector `array<float>[415]` theo đúng thứ tự mô hình | 161,0 MiB |
| Gold | `gold/predictions_v1` | `risk_score` (float32), `prediction`, phiên bản mô hình | 6,7 MiB |
| Streaming | `{bronze,silver,gold}/stream_*/run=<nhãn>` | sự kiện thô, sự kiện hợp lệ, điểm rủi ro, cảnh báo | — |

Bronze giữ giá trị dạng chuỗi để quy tắc Silver có thể thay đổi và chạy lại mà không cần nạp
lại. Silver **không** cắt bỏ các giá trị ngoài dải sinh lý (14 giá trị O2Sat trên toàn kho), vì
mô hình đóng băng được huấn luyện trên dữ liệu chưa cắt; Silver chỉ báo cáo số lượng.

### 3.3 Các bất biến dữ liệu và cơ chế bảo đảm

| Bất biến | Cơ chế | Bằng chứng |
|---|---|---|
| `(patient_id, ICULOS)` duy nhất | Silver đếm bản trùng, khác 0 thì dừng | `violations` trong mọi báo cáo batch = 0 |
| Thứ tự thời gian xác định | mọi window `partitionBy(patient_id).orderBy(ICULOS)` | test đảo thứ tự tệp đầu vào cho kết quả giống hệt |
| Cô lập theo bệnh nhân | bảng phân chia đóng băng, kiểm tra SHA-256 khi nạp | `split.assignment_sha256` |
| Đặc trưng nhân quả | mọi frame kết thúc ở dòng hiện tại | streaming = batch theo từng giờ |
| `source` chỉ là metadata | không thuộc 83 cột của mô hình | `test_source_is_not_a_model_feature` |
| `ICULOS` không phải thời gian đồng hồ | không dùng làm watermark | thiết kế streaming (mục 4.3) |

---

## 4. Thiết kế và hiện thực

### 4.1 ETL batch với PySpark

**Bronze** đọc 40.336 tệp với schema tường minh và `enforceSchema=false`, nên tệp nào có cột đổi
thứ tự sẽ bị từ chối thay vì bị đọc sai vị trí. Các tệp nhỏ được gom lại bằng cấu hình
`openCostInBytes` = 64 KB và `maxPartitionBytes` = 32 MB, cho khoảng 90 task thay vì khoảng
1.300 task với cấu hình mặc định.

**Silver** chuyển giá trị sang `double` và đổi literal `NaN` thành `NULL`. Bước này mang tính
quyết định: Spark coi `NaN` là một giá trị (lớn hơn mọi số khi so sánh, nên `max` sẽ trả về
`NaN`), còn Pandas coi `NaN` là thiếu. Silver kiểm định tính duy nhất của khoá, `ICULOS` không
rỗng, nhãn hợp lệ, và việc `ICULOS` tăng nghiêm ngặt theo đúng thứ tự dòng trong từng tệp.

**Gold** port sáu hàm đặc trưng của Pandas, mỗi hàm thành một biểu thức window của Spark:

| Họ đặc trưng | Pandas | Spark |
|---|---|---|
| Điền khuyết | `ffill` theo bệnh nhân → trung vị theo (tuổi, giới) → giá trị mặc định | `last(ignorenulls)` trên `unboundedPreceding..currentRow` + broadcast join với bảng trung vị |
| Trượt 6 giờ | `rolling(6).mean/var` + độ dốc OLS dạng đóng | `avg`/`var_samp`/5 tổng trên `rowsBetween(-5, 0)` |
| Sai phân | `diff(1)` | `col - lag(col, 1)` |
| Điểm lâm sàng | qSOFA, NEWS qua `np.select` | chuỗi `when` cùng thứ tự, cùng biên |
| Tích luỹ | `expanding().mean/min/max` | window `unboundedPreceding..currentRow` |
| Mặt nạ | `EtCO2.notna()` | `isNotNull` |

Sau đó là log có dấu → điền bằng giá trị đã fit → chuẩn hoá z-score với thống kê đóng băng →
lookback 5 giờ bằng `lag(k)`, ép kiểu float32 và đóng gói thành một `array<float>` 415 phần tử.

Hai lỗi hiệu năng được phát hiện bằng đo đạc (đo bằng script profiling trong quá trình phát
triển, không lưu thành artifact): vòng lặp `withColumn` khiến Catalyst phân tích lại toàn bộ
plan ở mỗi lần gọi; còn bảng tra trung vị dựng bằng literal `create_map` tốn một lượt gọi py4j
cho mỗi phần tử, khoảng 90 giây chỉ để dựng plan. Thay bằng `withColumns` và broadcast join đã
giảm thời gian dựng plan từ khoảng 109 giây xuống khoảng 7 giây.

### 4.2 Suy luận phân tán

Mô hình XGBoost được **broadcast** dưới dạng byte tới các executor và chấm điểm bằng
`mapInPandas`, mỗi task một luồng XGBoost. Hàm sigmoid và phép so sánh với ngưỡng được thực hiện
trên mảng float32 của numpy, đúng như bộ đánh giá gốc, để một xác suất nằm đúng trên ngưỡng được
phân loại giống nhau ở cả hai cài đặt. Đây là **suy luận thuần tuý**: không có bước fit, tinh
chỉnh hay đổi ngưỡng nào.

### 4.3 Xử lý luồng với Kafka và Structured Streaming

| Vấn đề | Quyết định | Lý do |
|---|---|---|
| Phân vùng | khoá Kafka = `patient_id`; `groupBy(patient_id).applyInPandasWithState` | mọi sự kiện của một bệnh nhân đi cùng partition và cùng trạng thái |
| Đặc trưng | tính lại trên toàn bộ lịch sử bệnh nhân mỗi lần cập nhật | đặc trưng tích luỹ (kể từ khi nhập viện) không thể vừa tăng dần vừa chính xác từng bit; builder một-bệnh-nhân cho kết quả trùng khớp từng bit với builder batch |
| Thời gian sự kiện | không dùng watermark | `ICULOS` là chỉ số giờ, không phải đồng hồ |
| Bản trùng | bản đến trước được giữ, sắp theo `ICULOS` trong trạng thái | Kafka giao hàng at-least-once |
| Sự kiện đến muộn | được chèn và chấm điểm đúng, gắn cờ `late=1`; không thu hồi điểm đã phát | điểm của giờ đến muộn chỉ phụ thuộc các giờ trước nó |
| Cảnh báo | phát khi rủi ro **vượt ngưỡng lần đầu** trong một đợt | một cảnh báo cho mỗi đợt, không lặp lại mỗi giờ |
| Giải phóng trạng thái | timeout theo processing time ở chế độ chạy liên tục | bệnh nhân xuất viện phải rời khỏi trạng thái |
| Đầu ra chính xác một lần | mỗi micro-batch ghi đè `run=<nhãn>/batch_id=<n>/` | batch được chạy lại sau sự cố thay thế chính nó, không nhân đôi |
| Phục hồi | checkpoint và state store trên HDFS | khởi động lại tiếp tục đúng offset và trạng thái |

Hai lỗi được phát hiện khi chạy thật chứ không phải khi đọc mã: (1) với timeout theo processing
time, Spark lập lịch một batch rỗng ở mỗi trigger, nên trigger `availableNow` không bao giờ kết
thúc; (2) dừng theo thời gian bằng `stop()` cắt ngang một micro-batch đang chạy. Cả hai đã được
khắc phục và ghi lại trong `BIGDATA_ARCHITECTURE.md`.

### 4.4 Hạ tầng Docker

* **Một image Spark cho mọi vai trò** (master, worker, driver, producer): PySpark từ chối chạy khi
  phiên bản Python của driver và worker khác nhau. Phiên bản thư viện được ghim giống máy chủ.
* **Replication 2 trên 2 DataNode:** mỗi block tồn tại trên cả hai node, nên hệ thống chịu được
  mất một DataNode. Replication do **client ghi** quyết định; client Hadoop trong Spark không đọc
  `hdfs-site.xml` của cụm và mặc định là 3, khiến mọi block do Spark ghi bị đánh dấu thiếu bản
  sao. Lỗi này được phát hiện bằng `hdfs fsck` khi chuẩn bị bàn giao, và khắc phục bằng cách đặt
  `dfs.replication` tường minh phía Spark.
* **Kafka lưu log trên volume:** cấu hình ban đầu để Kafka ghi vào `/tmp` trong container, nên
  dữ liệu topic mất khi container bị xoá. Đã sửa bằng `KAFKA_LOG_DIRS`, và kiểm chứng bằng cách
  xoá hẳn rồi tạo lại container: offset vẫn còn nguyên (mục 6.2).
* **Chạy trên Windows:** Hadoop cần `winutils.exe` (Apache không phát hành). Thay vì tải tệp nhị
  phân bên thứ ba, nhóm viết một lớp Java khoảng 60 dòng (`tools/hadoop-windows-shim`), biên dịch
  bằng JDK cục bộ ở lần chạy đầu. Lớp này không bao giờ được dùng trong Docker.

---

## 5. Phương pháp thực nghiệm

### 5.1 Câu hỏi nghiên cứu

* **RQ1 — Tính đúng đắn:** bản PySpark có tính ra cùng đặc trưng, cùng xác suất và cùng chỉ số
  với pipeline Pandas đã đóng băng không?
* **RQ2 — Phân tán:** công việc có thực sự chạy trên các worker và dữ liệu có thực sự phân tán
  trên các DataNode không?
* **RQ3 — Streaming:** điểm rủi ro sinh theo luồng có bằng điểm batch cho cùng giờ không, kể cả
  khi có bản trùng và khởi động lại?
* **RQ4 — Hiệu năng và khả năng mở rộng:** thời gian, throughput và bộ nhớ thay đổi thế nào khi
  dữ liệu tăng 1x → 20x?

### 5.2 Môi trường

AMD Ryzen 5 5500U (6 lõi / 12 luồng), 23,3 GiB RAM, SSD NVMe SK hynix 512 GB, Windows 11,
Python 3.13 (máy chủ) / 3.12 (container), Spark 4.1.3, Java 17. Cụm Docker chạy trên **cùng máy
này**. Chi tiết máy: `evidence_host.json`.

### 5.3 Khối lượng công việc và tính công bằng

* **Cùng một khối lượng cho mọi engine:** Silver → 415 đặc trưng đóng băng → mô hình đóng băng →
  xác suất; không huấn luyện, không ghi ra đĩa.
* **Pandas** là chính mã đóng băng (`build_model_matrix` + booster), chạy trong một tiến trình
  Python theo từng khối 2.000 bệnh nhân, vì toàn bộ kho không vừa RAM của máy. Đây là *một tiến
  trình*, không phải *một luồng*: XGBoost dự đoán đa luồng theo mặc định.
* **Spark cục bộ** dùng `local[*]` (12 luồng phần cứng) khi đã tắt Docker. **Spark cụm** dùng 2
  worker × 2 core trong Docker trên cùng máy, tức một phần ba số luồng.
* **Quy mô k** là kho dữ liệu nhân k lần với mã bệnh nhân khác nhau: **dữ liệu nhân bản, không
  phải dữ liệu lâm sàng độc lập**. Thí nghiệm đo khả năng xử lý khối lượng, không nói gì về chất
  lượng mô hình.
* **Bộ nhớ** là đỉnh RSS cộng trên toàn cây tiến trình của máy chạy driver; với cụm, đó chỉ là
  container driver (executor bị giới hạn 1.600 MB mỗi cái).
* **CPU-giây** đo trên toàn máy, gồm cả tiến trình nền, nên chỉ là cận trên.
* Mỗi cấu hình chạy **một lần**; bảng không có khoảng sai số.

---

## 6. Kết quả

### 6.1 Tính đúng đắn (RQ1)

**Tương đương Pandas ↔ PySpark trên toàn bộ hold-out** (8.067 bệnh nhân, 313.783 giờ;
`parity_holdout.json`). Khoá dòng được kiểm tra trùng khớp trước mọi phép so sánh giá trị.

| Họ biến đổi | Lệch mặt nạ NULL | Sai lệch tương đối lớn nhất |
|---|---:|---:|
| Giá trị Silver (40 cột) | 0 | **0** |
| Sinh hiệu sau điền khuyết | 0 | **0** |
| Trượt 6 giờ (trung bình, phương sai, độ dốc) | 0 | 4,3 × 10⁻¹¹ |
| Sai phân | 0 | **0** |
| qSOFA + NEWS | 0 | **0** |
| Tích luỹ (trung bình, min, max) | 0 | 3,3 × 10⁻¹⁵ |
| Mặt nạ EtCO2 | 0 | **0** |
| 83 cột chuẩn hoá | 0 | 1,4 × 10⁻¹¹ |
| **Ma trận float32 415 chiều** | — | **5 / 130.219.945 ô khác nhau**, mỗi ô ≤ 2,3 × 10⁻¹³ |
| **Xác suất** | — | **0 / 313.783 khác nhau** · 0 bất đồng nhãn |

Các sai lệch khác 0 đều thuộc các phép tổng trượt và tích luỹ: Pandas cộng dồn bằng thuật toán
trực tuyến có bù sai số, còn Spark cộng lại từng frame, nên hai bên trùng nhau tới mức làm tròn
chứ không trùng từng bit. Sau khi ép về float32, năm ô có giá trị sát 0 lệch nhau một ulp; không
ô nào làm thay đổi một xác suất nào. Commit Stage A (`7ec6b3c`) từng ghi rằng ma trận "trùng
từng bit"; nhận định đó chỉ đúng trên mẫu kiểm thử và được đính chính bởi kết quả trên.

Bộ kiểm thử `tests/test_spark_parity.py` (15 test) kiểm tra lại tương đương ở mỗi lần chạy, trên
142 bệnh nhân thật (gồm các ca nằm ICU ngắn nhất/dài nhất, ca sepsis, cả hai bệnh viện) và 5 ca
biên tổng hợp (thời gian nằm 1–2 giờ, chưa từng đo SBP/Resp, thiếu tuổi, giá trị phi sinh lý
phải được giữ nguyên).

**Tái lập chỉ số hold-out đóng băng** (mô hình và ngưỡng 0,45 giữ nguyên):

| | AUROC | AUPRC | Utility |
|---|---|---|---|
| Pandas đóng băng (01/10/2026) | 0,828629060262 | 0,114861310114 | 0,392626674159 |
| Spark `local[*]` (Windows) | trùng khớp | trùng khớp | trùng khớp |
| Spark cụm (Linux) | +2,9 × 10⁻¹⁰ | +7,4 × 10⁻¹² | trùng khớp |

Chạy cục bộ: sai lệch bằng 0 cho cả 9 tổ hợp {AUROC, AUPRC, Utility} × {Full, SetA, SetB}.
Chạy trên cụm: ma trận nhầm lẫn và Utility trùng khớp trên mọi cohort (mọi quyết định theo ngưỡng
đều giống nhau); AUROC/AUPRC lệch tối đa 3,8 × 10⁻⁹. Nguyên nhân đã được truy tới gốc
(`cross_platform_numeric.json`): vector đặc trưng trùng khớp từng bit giữa hai nền tảng
(0 / 1.552.210 dòng khác nhau); margin của XGBoost trùng khớp; riêng hàm `exp` float32 của numpy
2.3.5 cho kết quả khác nhau giữa bản build Windows và Linux (33.014 / 200.001 đầu vào giống hệt,
lệch tối đa 1,2 × 10⁻⁷). Nhóm **không** sửa hàm sigmoid dùng chung, vì làm vậy sẽ thay đổi đầu ra
của mô hình đóng băng trên chính Windows.

**Về so sánh với Sepsyd.** Mô hình Sepsyd là bản dự thi đã huấn luyện sẵn của nhóm tác giả, và
tập hold-out của đề tài được rút từ chính tập huấn luyện công khai của Challenge. Tác giả không
công bố mã huấn luyện hay danh sách bệnh nhân đã dùng, nên **không thể loại trừ** khả năng các bệnh
nhân hold-out nằm trong dữ liệu huấn luyện của Sepsyd — nhưng điều đó cũng **chưa được xác lập**.
Vì sự chồng lấn tiềm ẩn này, Sepsyd **không** được dùng ở bất kỳ đâu trong báo cáo như một thước
đo khả năng tổng quát hoá.

### 6.2 Xử lý phân tán (RQ2)

| Nhận định | Bằng chứng (REST API của Spark, `hdfs fsck`, `kafka-get-offsets`) |
|---|---|
| Batch chạy trên worker | executor 0: 115 task, executor 1: 111 task, **driver: 0 task** (`spark_cluster_1x.json`) |
| Streaming chạy trên worker | 609 / 227 / 619 / 658 task trên worker ở bốn lần chạy, driver **0** (`stream_cluster_phase1/2.json`, `demo_live.json`, `demo_20261019_1045.json`) |
| Lưu trữ phân tán | hai block 128 MB của một tệp 255 MB nằm trên hai DataNode khác nhau (`hdfs_small_files.json`) |
| Chịu lỗi | replication 2: `hdfs fsck /sepsis` → HEALTHY, 43.229 block, 0 thiếu bản sao, replication trung bình 2,0 (`evidence_cluster.json`) |
| Kafka lưu bền | sau khi **xoá hẳn và tạo lại** container Kafka, offset của buổi diễn tập thứ nhất vẫn còn (925 sự kiện / 26 cảnh báo); sau buổi diễn tập thứ hai là 1.850 / 52 = 2 × (925 / 26) (`evidence_cluster.json`) |

Các lần chạy `local[*]` đều ghi `0 worker executors` trong báo cáo, nên một kết quả cục bộ không
thể bị trình bày như một kết quả phân tán.

### 6.3 Hiệu năng và khả năng mở rộng (RQ4)

Bảng sau được sinh từ `scaling_*.json` (`benchmark_summary.md`):

| Engine | Quy mô | Số dòng | Giây | Dòng/giây | Đỉnh RSS (GiB) | CPU-giây (toàn máy) |
|---|---:|---:|---:|---:|---:|---:|
| Pandas (mã đóng băng, 1 tiến trình) | 1x | 1.552.210 | 368,8 | 4.209 | 1,23 | 1.447 |
| Pandas (mã đóng băng, 1 tiến trình) | 5x | 7.761.050 | 1.697,4 | 4.572 | 1,23 | 5.241 |
| Spark cụm (2 worker × 2 core) | 1x | 1.552.210 | 110,9 | 13.995 | 0,80 | 972 |
| Spark cụm (2 worker × 2 core) | 5x | 7.761.050 | 330,8 | 23.463 | 0,83 | 1.751 |
| Spark cụm (2 worker × 2 core) | 10x | 15.522.100 | 628,9 | 24.680 | 0,93 | 3.376 |
| Spark `local[*]` (12 luồng) | 1x | 1.552.210 | 91,2 | 17.026 | 6,23 | 913 |
| Spark `local[*]` (12 luồng) | 5x | 7.761.050 | 212,8 | 36.468 | 9,82 | 2.163 |
| Spark `local[*]` (12 luồng) | 10x | 15.522.100 | 317,5 | 48.887 | 10,08 | 3.230 |
| Spark `local[*]` (12 luồng) | 20x | 31.044.200 | 568,4 | 54.616 | 10,22 | 6.397 |

Tăng tốc ở những quy mô có số đo của cả hai engine:

| Quy mô | Pandas (giây) | Spark cục bộ (giây) | Spark cụm (giây) | Cục bộ so với Pandas | Cụm so với Pandas |
|---:|---:|---:|---:|---:|---:|
| 1x | 368,8 | 91,2 | 110,9 | **nhanh hơn 4,0×** | **nhanh hơn 3,3×** |
| 5x | 1.697,4 | 212,8 | 330,8 | **nhanh hơn 8,0×** | **nhanh hơn 5,1×** |

![Khả năng mở rộng](../reports/bigdata/benchmark_scaling.png)

*Hình 2. Thời gian và throughput theo quy mô dữ liệu (đo thực tế).*

**Nhận xét.**

1. **Spark nhanh hơn pipeline Pandas gốc, và khoảng cách tăng theo dữ liệu:** 4,0 lần ở 1x và
   8,0 lần ở 5x.
2. **Pandas tăng tuyến tính, và điều này được đo chứ không giả định.** Throughput gần như không
   đổi (4.209 → 4.572 dòng/giây), nên thời gian tăng theo dữ liệu: 5 lần số dòng tốn 4,6 lần thời
   gian. *Ngoại suy, không đo:* với tốc độ đó, quy mô 20x sẽ mất khoảng 1,9 giờ, so với 9,5 phút
   của Spark cục bộ.
3. **Throughput của Spark tăng rồi bão hoà.** Spark cục bộ tăng từ 17.026 (1x) lên 48.887 (10x)
   và 54.616 dòng/giây (20x): các chi phí cố định (khởi động JVM, dựng plan, broadcast mô hình,
   khởi động Python worker) chỉ trả một lần và được dàn trải trên nhiều dòng hơn, cho tới khi 12
   luồng phần cứng đều bận. Cụm 4 core bão hoà sớm hơn, ở khoảng 24.000 dòng/giây từ 5x.
4. **Spark làm được nhiều việc hơn trên mỗi CPU-giây ở quy mô lớn:** Pandas đạt khoảng
   1.070–1.480 dòng/CPU-giây, Spark cục bộ từ 1.700 (1x) lên 4.853 (20x). JVM tính mọi
   tổng hợp window của một bệnh nhân trong một lượt duyệt đã sắp xếp, còn mã Pandas gốc chạy một
   `groupby().transform(lambda …)` cho mỗi cột đặc trưng.
5. **Spark trả giá bằng bộ nhớ.** Pandas theo khối giữ 1,23 GiB ở mọi quy mô; Spark cục bộ đạt
   đỉnh 6,23 GiB ở 1x và ổn định quanh 10 GiB từ 5x tới 20x. Spark xử lý theo partition và spill
   ra đĩa nên bộ nhớ không tăng theo dữ liệu, nhưng mức sàn cao hơn nhiều lần.
6. **Cụm chậm hơn chế độ cục bộ trên máy này là điều dự kiến:** nó có 4 core so với 12 luồng,
   chạy trong máy ảo và đọc dữ liệu qua HDFS. Vai trò của cụm trong đề tài là chứng minh xử lý
   phân tán (mục 6.2), không phải để thắng một máy mạnh hơn.

**Giới hạn của phép so sánh.** Phía Pandas là mã tham chiếu đóng băng, không phải một cài đặt
đơn máy được tối ưu. Một cài đặt NumPy vector hoá chuyên biệt sẽ thu hẹp khoảng cách; chính
builder một-bệnh-nhân viết cho streaming đã tính cùng các đặc trưng với trung vị 85,6 ms/bệnh
nhân (`evidence_builder.json`). Kết luận của đề tài vì vậy hẹp hơn: *với pipeline như đã đặc tả,
bản port Spark nhanh hơn, mở rộng dưới tuyến tính cho tới khi hết lõi, và giữ bộ nhớ có giới
hạn* — đo trên một máy, mỗi điểm một lần chạy.

### 6.4 Pipeline batch đầy đủ theo giai đoạn (quy mô 1x)

| Giai đoạn | Spark cục bộ (giây) | Spark cụm (giây) | Ghi chú |
|---|---:|---:|---|
| Bronze — nạp dữ liệu | 57,9 | 131,0 | cụm đọc 40.336 tệp nhỏ qua RPC của HDFS |
| Silver — biến đổi và kiểm định | 107,0 | 63,6 | |
| Gold — 415 đặc trưng | 86,2 | 158,4 | 12 luồng cục bộ so với 4 core executor |
| Gold — suy luận | 40,9 | 29,0 | executor Linux fork được Python worker; Windows thì không |
| Đánh giá hold-out | 65,9 | 61,0 | chỉ số Utility tính bằng Python trên driver |
| **Tổng** | **359,7** | **444,0** | |

### 6.5 Bài toán small files của HDFS

Cùng 255.057.613 byte (`hdfs_small_files.json`, đo khi replication còn bằng 1):

| Cách nạp | Giây | Số block HDFS |
|---|---:|---:|
| 40.336 tệp (mỗi bệnh nhân một tệp, ~6,3 KB) | **956,2** | 40.336 |
| 1 tệp gộp | **5,4** | 2 |

Nạp chậm hơn **177 lần** chỉ vì số lượng tệp: mỗi tệp tốn một cặp RPC tạo/hoàn tất tới NameNode,
một lần cấp phát block và một pipeline DataNode. Chi phí này xuất hiện lại khi Spark đọc landing
zone (Bronze mất 131 giây trên cụm so với 58 giây cục bộ). Bronze nén kho dữ liệu thành Parquet
một lần (28,5 MiB), nên không vùng nào phía sau phải đọc lại các tệp nhỏ. Một nguồn cấp dữ liệu
thực tế nên ghi các tệp theo lô, không phải mỗi bệnh nhân một tệp.

### 6.6 Streaming (RQ3)

**Streaming bằng batch.** `verify_stream_vs_batch.py` so sánh mọi giờ được chấm theo luồng với
dự đoán batch cho cùng giờ:

| Lần chạy | Bệnh nhân | Giờ bệnh nhân | Chấm hai lần | Trùng từng bit với batch | Bất đồng |
|---|---:|---:|---:|---:|---:|
| Demo cục bộ (nguồn thư mục) | 10 | 120 | 0 | 120 / 120 | 0 |
| Cụm, Kafka, có khởi động lại | 140 | 4.993 | 0 | **4.993 / 4.993** | 0 |
| Cụm, Kafka, diễn tập demo lần 1 | 30 | 903 | 0 | **903 / 903** | 0 |
| Cụm, Kafka, diễn tập demo lần 2 (đúng lệnh trong `DEMO_BIGDATA.md`) | 30 | 903 | 0 | **903 / 903** | 0 |

Lần chạy trên cụm có hai pha (`stream_cluster_phase{1,2}.json`):

* **Pha 1:** phát lại 100 bệnh nhân hold-out — 3.731 sự kiện, trong đó 73 bản trùng được chèn
  cố ý; kết quả 3.658 giờ được chấm và 106 cảnh báo.
* **Pha 2:** trong lúc tác vụ **đang dừng**, phát thêm 40 bệnh nhân mới và toàn bộ sự kiện của 5
  bệnh nhân đã được chấm (1.578 sự kiện). Tác vụ khởi động lại tiếp tục từ offset đã checkpoint
  (batch 12), khôi phục trạng thái của 100 bệnh nhân (140 sau pha 2), chấm đúng 1.335 giờ mới, và
  loại bỏ toàn bộ sự kiện gửi lại.

Tổng số cảnh báo 152 = 106 + 46 được ghi độc lập trong hai báo cáo pha; số sự kiện đã phát được đếm lại một cách tất định trong `evidence_producer.json`. Offset Kafka tương ứng
(5.309 sự kiện, 152 cảnh báo) đã được quan sát trực tiếp lúc chạy, nhưng **không còn đọc lại
được**: khi đó Kafka ghi log vào `/tmp` của container, nên dữ liệu topic mất khi stack bị gỡ.
Lỗi cấu hình này đã được sửa, và tính bền vững được kiểm chứng ở buổi diễn tập demo (mục 6.2).

**Độ trễ.**

| | Demo cục bộ (Windows) | Cụm (Kafka) |
|---|---|---|
| Sự kiện / bệnh nhân | 128 / 10 | 5.309 / 140 (lần chạy bằng chứng) · 925 / 30 (mỗi lần diễn tập) |
| Trigger micro-batch | 3 giây | 5 giây |
| Độ trễ nạp → chấm, trung vị theo batch | 4,6 – 9,4 giây | 11,8 – 21,8 giây (pha 1) · 13,5 – 21,5 giây (diễn tập 1) · 15,2 – 22,6 giây (diễn tập 2) |

Độ trễ được đo từ dấu thời gian Kafka nhận sự kiện tới lúc executor chấm điểm, nên đã gồm thời
gian chờ trigger tiếp theo. Ở pha 2, trung vị là 55,7 giây vì sự kiện đã nằm chờ trong Kafka
suốt thời gian tác vụ dừng; đó là quá trình phục hồi, không phải độ trễ vận hành. Mức trễ này
phù hợp với sinh hiệu ICU theo giờ (một quan sát mới mỗi 60 phút) nhưng không phù hợp với dữ liệu
sóng liên tục. Chi phí chính là việc tính lại toàn bộ lịch sử bệnh nhân mỗi lần cập nhật (trung
vị 85,6 ms, p95 118,2 ms mỗi bệnh nhân), đổi lại kết quả chính xác từng bit.

---

## 7. Thảo luận

**Big Data mang lại gì cho bài toán này?** Thứ nhất, *khả năng mở rộng có giới hạn bộ nhớ*:
Spark xử lý 31 triệu dòng với bộ nhớ không đổi, điều mà pipeline Pandas gốc chỉ làm được khi
được viết lại thủ công theo khối. Thứ hai, *mô hình xử lý luồng có trạng thái và có khả năng
phục hồi*: Kafka cùng checkpoint của Structured Streaming cho phép dừng và khởi động lại tác vụ
mà không mất hay nhân đôi giờ bệnh nhân nào. Đây là yêu cầu bắt buộc của một hệ thống cảnh báo
lâm sàng, và rất khó tự xây dựng trên Pandas. Thứ ba, *tách biệt lưu trữ với tính toán*: HDFS
giữ các vùng dữ liệu độc lập với vòng đời của tác vụ, và mọi giai đoạn đều chạy lại được từ
vùng trước đó.

**Big Data không miễn phí.** Spark có chi phí cố định đáng kể (vài chục giây khởi động và dựng
plan), mức sàn bộ nhớ cao, và HDFS xử lý kém các tệp nhỏ. Ở quy mô một bệnh viện, một cài đặt đơn
máy được tối ưu tốt có thể đủ; lợi thế của Spark lộ rõ khi dữ liệu tăng và khi cần xử lý luồng
có trạng thái.

**Tính đúng đắn là điều kiện tiên quyết của việc di chuyển hệ thống.** Phần lớn công sức của đề
tài dành cho việc chứng minh hệ thống mới tính ra *cùng một kết quả*. Quá trình đó phát hiện
những khác biệt mà một phép kiểm tra hời hợt sẽ bỏ sót: `NaN` so với `NULL`, thứ tự cộng dồn của
phép tổng trượt, hàm `exp` của numpy khác nhau giữa hai hệ điều hành, và replication do phía
client quyết định.

---

## 8. Hạn chế

* **Một máy vật lý.** "Cụm" là các container trên cùng một máy với 4 core executor. Nó chứng minh
  được tính phân tán (block HDFS trên hai DataNode, task trên hai executor) nhưng không chứng minh
  được tăng tốc nhờ thêm phần cứng.
* **Dữ liệu HDFS và Kafka nằm trong ổ đĩa ảo của Docker Desktop trên `C:`.** Named volume được
  chọn từ đầu để tránh rủi ro DataNode từ chối cơ chế mô phỏng quyền của bind mount NTFS; phương
  án bind mount **chưa được thử**, nên đây là biện pháp phòng ngừa chứ không phải lỗi đã quan sát.
* **Sai khác số học giữa nền tảng** (hàm `exp` float32, mục 6.1): quyết định không đổi,
  AUROC/AUPRC lệch ở chữ số thập phân thứ chín.
* **Nhánh xử lý sự kiện đến muộn chỉ được kiểm thử đơn vị**, chưa được kích hoạt trên cụm: các
  giờ bị đảo thứ tự đến cách nhau 2 giây và rơi vào cùng một micro-batch 5 giây, nơi trạng thái tự
  sắp xếp lại chúng.
* **Kiểm thử parity khẳng định ma trận trùng khớp từng bit trên mẫu cố định của nó.** Kiểm thử
  luôn đạt vì mẫu xác định, nhưng trên toàn hold-out có 5 ô lệch một ulp (mục 6.1).
* **Mỗi cấu hình chạy một lần**, không có khoảng sai số; tiến trình nền chỉ được kiểm soát bằng
  cách tắt Docker khi đo cục bộ.
* **Offset Kafka của lần chạy bằng chứng không còn đọc lại được** (mục 6.6); các con số được đối
  chiếu qua báo cáo pha và qua buổi diễn tập sau khi sửa lỗi.
* **Chưa đẩy lên GitHub:** tài khoản đang xác thực không có quyền ghi vào repo (HTTP 403).

## 9. Hướng phát triển

1. **Đặc trưng streaming tăng dần có chứng minh chính xác** cho các họ đặc trưng có cửa sổ hữu
   hạn, giữ việc tính lại toàn bộ chỉ cho các đặc trưng tích luỹ, để giảm độ trễ.
2. **Định dạng bảng có giao dịch** (Delta Lake hoặc Apache Iceberg) cho các vùng Silver/Gold:
   MERGE, time travel và nén tệp nhỏ tự động.
3. **Triển khai đa máy** trên YARN hoặc Kubernetes để đo tăng tốc thật theo số node.
4. **Nén landing zone** (gom tệp theo lô trước khi đưa vào HDFS), loại bỏ chi phí small files.
5. **Event time thật** nếu nguồn cấp có dấu thời gian đồng hồ, kèm watermark và xử lý dữ liệu đến
   muộn theo thời gian.
6. **Huấn luyện phân tán** (Spark ML hoặc XGBoost4J-Spark) dưới cùng giao thức đóng băng, để đóng
   vòng MLOps trên dữ liệu lớn.
7. **Giám sát vận hành** (Prometheus/Grafana cho độ trễ, độ trễ tiêu thụ Kafka, kích thước state)
   và **bảo mật** (Kerberos cho HDFS, TLS/SASL cho Kafka).
8. **Lặp lại benchmark** nhiều lần để có khoảng tin cậy, và kiểm thử sự kiện đến muộn trên cụm
   với độ trễ lớn hơn chu kỳ trigger.

## 10. Kết luận

Đề tài đã xây dựng một pipeline Big Data đầy đủ — Kafka, HDFS, Spark batch và Spark Structured
Streaming, đóng gói bằng Docker — cho bài toán cảnh báo sớm nhiễm khuẩn huyết, và chứng minh
bằng số đo rằng hệ thống mới tính ra cùng kết quả với pipeline gốc: xác suất trùng khớp từng bit
trên toàn bộ hold-out, chỉ số đóng băng được tái lập chính xác, và streaming trùng khớp với batch
qua cả một lần khởi động lại. Trên cùng phần cứng, Spark nhanh hơn 4–8 lần, xử lý được 31 triệu
dòng với bộ nhớ có giới hạn, và đi kèm những đánh đổi đã được định lượng: chi phí cố định, mức
sàn bộ nhớ, và chi phí small files của HDFS.

---

## Phụ lục A — Bảng truy vết bằng chứng

| Nhận định | Tệp bằng chứng (`reports/bigdata/`) |
|---|---|
| Batch toàn kho 359,7 s cục bộ / 444,0 s cụm; thời gian từng giai đoạn | `spark_local_1x.json`, `spark_cluster_1x.json` |
| Tái lập chỉ số đóng băng (sai lệch 0 cục bộ) | `spark_local_1x.json` → `frozen_metric_comparison` |
| Lệch AUROC/AUPRC trên cụm và nguyên nhân `exp` của numpy | `spark_cluster_1x.json`, `cross_platform_numeric.json` |
| Parity toàn hold-out (5 ô, 0 xác suất) | `parity_holdout.json` |
| Task trên worker, driver 0 task | `spark_cluster_1x.json`, `stream_cluster_phase1.json`, `stream_cluster_phase2.json`, `demo_live.json` → `executors` |
| Streaming = batch (120, 4.993, 903, 903 giờ) | `stream_vs_batch_local_demo.json`, `stream_vs_batch_cluster.json`, `stream_vs_batch_demo_live.json`, `demo_check.json` |
| Hai buổi diễn tập demo trên cụm | `demo_live.json`, `demo_20261019_1045.json` |
| Hai pha, khởi động lại, 106 + 46 cảnh báo | `stream_cluster_phase1.json`, `stream_cluster_phase2.json` |
| Số sự kiện đã phát (3.731 / 1.578 / 925), số bản trùng, 213 giờ gửi lại; 1.548 − 213 = 1.335 | `evidence_producer.json` (đếm lại tất định bằng chính hàm của producer) |
| Bảng mở rộng, tăng tốc, hình 2 | `scaling_pandas_1x.json`, `scaling_pandas_5x.json`, `scaling_spark_local.json`, `scaling_spark_cluster_1x5x.json`, `scaling_spark_cluster_10x.json`, `benchmark_summary.md`, `benchmark_scaling.png` |
| Small files 956,2 s / 5,4 s, block trên hai DataNode | `hdfs_small_files.json` |
| 2 DataNode, 2 worker, dung lượng các vùng HDFS, `fsck` HEALTHY/replication 2, Kafka bền vững (1.850 / 52) | `evidence_cluster.json` |
| Dung lượng vùng cục bộ (28,5 / 17,0 / 161,0 MiB) | `evidence_lake.json` |
| Builder streaming 85,6 ms trung vị, trùng khớp với builder batch | `evidence_builder.json` |
| Phần cứng (NVMe, 6/12 lõi, 23,3 GiB) | `evidence_host.json` |
| Độ trễ demo cục bộ 4,6–9,4 s | `demo_local_stream.json` |
| Thời gian dựng plan 109 s → ~7 s; 90 s → 0,56 s | đo bằng script profiling khi phát triển, **không lưu thành artifact** |

## Phụ lục B — Tái lập

```bash
pytest tests/                                      # 176 passed, 3 skipped (thiếu Airflow SDK)
python scripts/bigdata/run_batch_pipeline.py --label spark_local_1x
python scripts/bigdata/parity_report.py --split holdout
python scripts/bigdata/benchmark_scaling.py --engine pandas --scales 1 --label scaling_pandas_1x
SPARK_SHUFFLE_PARTITIONS=64 SPARK_DRIVER_MEMORY=5g \
  python scripts/bigdata/benchmark_scaling.py --engine spark --scales 1,5,10,20 --label scaling_spark_local
python scripts/bigdata/summarize_benchmarks.py
python scripts/bigdata/collect_evidence.py host    # tương tự: lake, builder, cluster
```

Các bước cụm, HDFS, Kafka và dashboard: [`RUNBOOK_BIGDATA.md`](RUNBOOK_BIGDATA.md) và
[`DEMO_BIGDATA.md`](DEMO_BIGDATA.md).
