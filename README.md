# Camera AI — Hỗ trợ Giám thị Phòng thi

Hệ thống nhận diện **11 nhãn giám sát phòng thi** (**5 hành vi thí sinh** bằng `YOLO11n` + **4 nhãn người & vật tra cứu phòng thi** từ bộ phát hiện phụ `yolo11n.pt` + **2 nhãn giám sát giấy thi / giấy nhỏ nghi vấn**) trên ảnh, video và webcam, chạy **CPU-only**, offline hoàn toàn trên ổ `E:`. Chính sách mặc định trong `01_code/config/project.json` khóa `external_pretrained_allowed = false` (chuyển giao tri thức từ checkpoint cục bộ `01_code/models/pretrained/yolo11n.pt` chỉ được bật qua cờ opt-in tường minh `--allow-external-pretrained --init-weights`). AI chỉ đưa dấu hiệu để giám thị xem xét, không tự kết luận gian lận.

---

## Cấu trúc 4 phần đối xứng

```text
E:\Mo_Hinh_Train\
├── 01_code/                      # [1] MÃ NGUỒN, CẤU HÌNH & MODEL
│   ├── config/                   #     Cấu hình hệ thống, registry model, catalog chống rò rỉ & deps
│   ├── core/                     #     11 module lõi (runtime, models, dataset, evaluation, quality_gate, review, ...)
│   ├── models/                   #     Checkpoint hiện hành (selected_5behaviors_20261022.pt), ứng viên Wave 1/2 & pretrained/yolo11n.pt
│   ├── outputs/                  #     Kết quả chạy của luồng Code / Quản lý
│   ├── scripts/                  #     16 lệnh CLI chi tiết (extract_frames, clean_dataset, materialize, delta_remediation, run_finetune_experiment, promote_model, ...)
│   └── main.py                   #     Cổng chạy cho Dev / Quản lý
│
├── 02_test/                      # [2] KIỂM THỬ, ĐÁNH GIÁ & BÁO CÁO
│   ├── outputs/                  #     Kết quả chạy của Tester
│   ├── reports/                  #     6 hồ sơ & báo cáo chính thức
│   ├── tests/                    #     368+ bài unittest tự động (19 file test, tự dọn rác)
│   └── main.py                   #     Cổng chạy cho Tester
│
├── 03_user/                      # [3] ỨNG DỤNG NGƯỜI DÙNG & TÀI LIỆU
│   ├── camera/                   #     realtime.py (NMS IoU, --class-conf, --object-imgsz, lưu ảnh gốc), hud.py, alerts.py (FSM 3 mức + alert_evidence/), paper_monitor.py v2
│   ├── docs/                     #     Tài liệu hoàn chỉnh (reports/ & slides/)
│   ├── outputs/                  #     Ảnh/video dự đoán, snapshot HUD, captured_raw/, alert_evidence/ & session.json
│   └── main.py                   #     Cổng chạy cho Người dùng
│
├── 04_datasets/                  # [4] KHO DỮ LIỆU TRAIN & VALIDATION (CHỈ ĐỌC)
│   ├── clean/                    #     val_5classes/ | train_pilot_203/ | curated_v2_upper_body_20261205_UTC/ | independent_test_v2_20261205_UTC/ | user_confirmed_1820_* | trial_200_*
│   └── raw/                      #     Các nguồn ảnh thô đã kiểm kê (chỉ đọc)
│
├── MO_DEMO_CAMERA_AI.cmd         # Launcher mở nhanh Demo Webcam / Video dự phòng (--conf, --class-conf, --iou, --min-hits, --device-profile, --object-imgsz, --paper-detector, --save-alert-evidence)
├── LAM_SACH_DATASET.cmd          # Launcher kiểm toán / lọc dữ liệu đầu vào trước duyệt người
├── TRAIN_LAI_TU_DAU.cmd          # Launcher huấn luyện an toàn có khóa vòng đời & kiểm tra
├── TRAIN_200_ANH.cmd             # Launcher chạy thí nghiệm chẩn đoán 200 ảnh có khóa vòng đời & kiểm tra
└── README.md                     # Hướng dẫn duy nhất của toàn dự án
```

---

## 11 nhãn giám sát phòng thi

### 5 lớp hành vi thí sinh cố định (`YOLO11n` 5 lớp)

| ID | Tên lớp | Nhãn HUD tiếng Việt | Nhóm cảnh báo (`category`) | Ý nghĩa |
|---:|---|---|---|---|
| `0` | `backwardMove` | `Quay sau` | `behavior` *(có cảnh báo)* | Quay ra đằng sau |
| `1` | `correctPosture` | `Tu the binh thuong` | — *(không cảnh báo)* | Tư thế làm bài bình thường |
| `2` | `leftSideMove` | `Quay trai` | `behavior` *(có cảnh báo)* | Quay / nghiêng trái *(theo người được quan sát)* |
| `3` | `passingNotes` | `Trao giay` | `behavior` *(có cảnh báo)* | Trao / chuyển giấy giữa hai người |
| `4` | `rightSideMove` | `Quay phai` | `behavior` *(có cảnh báo)* | Quay / nghiêng phải *(theo người được quan sát)* |

### 6 nhãn ngữ cảnh, vật tra cứu & giấy thi (`--object-detector` & `--paper-detector`)

| ID | Tên lớp | Nhãn HUD tiếng Việt | Nhóm cảnh báo (`category`) | Nguồn & ý nghĩa |
|---:|---|---|---|---|
| `0` *(COCO)* | `person` | `Nguoi` | — *(không cảnh báo)* | Ngữ cảnh thí sinh; đồng thời cung cấp `person_boxes` để loại trừ áo trắng/cổ áo/khuôn mặt cho `paper_monitor` v2 |
| `67` *(COCO)* | `cell phone` | `Dien thoai` | `lookup_item` *(có cảnh báo)* | Điện thoại di động (có trong cả 3 profile `phone`, `handheld`, `exam_items`) |
| `65` *(COCO)* | `remote` | `Thiet bi cam tay` | `lookup_item` *(có cảnh báo)* | Thiết bị cầm tay nhỏ nghi vấn (có trong `handheld` và `exam_items`) |
| `73` *(COCO)* | `book` | `Sach/Tai lieu` | `lookup_item` *(có cảnh báo)* | Sách, vở, tài liệu tra cứu (có trong profile mặc định `exam_items`) |
| `900` | `exam_paper` | `Giay thi` | — *(không cảnh báo)* | Tờ đề / bài làm chính trên bàn (`--paper-detector on` hoặc trọng số YOLO tùy chỉnh) |
| `901` | `small_paper_suspect` | `Giay nho nghi van` | `paper_suspect` *(có cảnh báo)* | Tờ giấy nhỏ bất thường (nghi phao thi) trên bàn, đã lọc áo trắng/chói sáng/mặt bàn sáng |

---

## Mở nhanh Demo Camera AI (`MO_DEMO_CAMERA_AI.cmd`)

> **Miễn trừ trách nhiệm:** `AI chỉ hỗ trợ giám thị — không tự kết luận gian lận.` Hệ thống hiện là nguyên mẫu nghiên cứu CPU-only, offline trên ổ `E:` (`production_certified = false`).

- Cấu hình realtime tách biệt hoàn toàn với giao thức đánh giá cố định (`evaluation.json` giữ khóa `iou = 0.7`): `01_code/config/realtime.json` mặc định `iou = 0.45`, `ai_rest_seconds = 0.25`, `min_hits = 1`, `filter_window = 4`, `target_fps = 15`.
- **Bộ xác nhận cảnh báo 3 mức (`03_user/camera/alerts.py`):** chuyển trạng thái có kiểm soát `NORMAL` → `SUSPECT` → `CONFIRMED_ALERT` (mặc định `--alert-confirm-frames 3 --alert-confirm-seconds 1.0 --alert-cooldown 5.0`), chống nhiễu 1 khung hình, hỗ trợ lưu cặp bằng chứng ảnh gốc + HUD (`--save-alert-evidence` → `alert_evidence/evidence_manifest.json`).
- **Bộ phát hiện phụ vật tra cứu (`--object-detector auto|on|off`):** mặc định `--device-profile exam_items` (`person`, `remote`, `cell phone`, `book`; tùy chọn `handheld` hoặc `phone`, `--object-classes`, `--object-weights`, `--object-conf 0.25`, `--object-every-n 2`, và tùy chọn tăng độ phân giải riêng cho vật nhỏ `--object-imgsz 640` mà vẫn giữ model hành vi ở `imgsz=416`).
- **Giám sát giấy thi & giấy nhỏ nghi vấn v2 (`--paper-detector on|off`):** dùng `person_boxes` loại trừ vùng thân trên/mặt/áo trắng trước morphology, kiểm tra tương phản cục bộ & độ sắc biên cạnh để tránh báo giả trên cổ áo trắng/chói sáng/mặt bàn sáng, và tiếp nhận trực tiếp nhãn YOLO `exam_paper`/`small_paper`/`cheat_sheet` khi nạp `--object-weights` tùy chỉnh.
- **Ngưỡng tin cậy riêng từng lớp (`--class-conf`):** cho phép tinh chỉnh độc lập các lớp khó như `--class-conf "passingNotes=0.25,rightSideMove=0.40"` mà không làm thay đổi `inference_options()`.
- **Quan sát phiên chạy (`session.json`):** ghi đầy đủ `ai_detections_per_class`, `object_detections_per_class`, `paper_detections_per_class`, `confirmed_alerts_by_category` (`behavior`, `lookup_item`, `paper_suspect`), `class_conf`, `object_imgsz`, `alert_confirmation`, `object_detector` và `paper_detector`.

```powershell
# Xem hướng dẫn đầy đủ (không mở webcam)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --help

# Kiểm tra checkpoint 5 hành vi, bộ phát hiện phụ, SHA-256 và cấu hình CPU (không mở webcam)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --check

# Mở webcam trực tiếp với đầy đủ tính năng Wave 1/2/3 (gói exam_clean bỏ remote nhiễu, ROI crop, giấy thi v3 + desk-roi, ngưỡng từng lớp & lưu bằng chứng)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --camera 0 --conf 0.35 --class-conf "passingNotes=0.25,remote=0.45,cell_phone=0.22" --device-profile exam_clean --object-roi-crop on --object-every-n 3 --paper-detector on --desk-roi "0.05,0.40,0.95,1.0" --save-alert-evidence

# Hoặc giữ exam_items và siết riêng ngưỡng remote để chặn cảnh báo giả (luôn bọc dấu ngoặc kép quanh giá trị có dấu phẩy/dấu bằng)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --camera 0 --conf 0.35 --class-conf "passingNotes=0.25,remote=0.45,cell_phone=0.22" --device-profile exam_items --object-conf 0.25 --paper-detector on --save-alert-evidence

# Chạy chế độ VIDEO DEMO DỰ PHÒNG (luôn hiện nhãn "NGUON: VIDEO DEMO DU PHONG", không mở webcam)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --video "E:\duong_dan\video_demo.avi" --once --iou 0.45 --device-profile exam_clean --paper-detector on --capture-clean-frames
```

**Phím điều khiển trong cửa sổ hiển thị:**
- **`Q` / `Esc`**: Thoát sạch, dừng thread, gọi `camera.release()` + `cv2.destroyAllWindows()` và ghi `03_user\outputs\realtime_<UTC>\session.json`.
- **`Space`**: Tạm dừng / tiếp tục hiển thị (`TAM DUNG` ↔ `DANG CHAY`, tự bù thời gian tạm dừng cho bộ đếm xác nhận cảnh báo).
- **`S`**: Chụp ảnh khung hình **kèm HUD/box** vào `03_user\outputs\realtime_<UTC>\snapshots\`.
- **`C`**: Lưu ảnh **gốc sạch (không box, không HUD)** vào `03_user\outputs\realtime_<UTC>\captured_raw\` kèm `capture_manifest.json` (`approved=false`, `training_accepted=false`; có thể bật tự động định kỳ bằng `--capture-clean-frames --capture-interval 2.0`).

---

## Lệnh chạy nhanh (PowerShell)

```powershell
$py = 'E:\Mo_Hinh_Train\.venv\Scripts\python.exe'

# 1. NGƯỜI DÙNG (03_user -> 03_user\outputs)
& $py -B E:\Mo_Hinh_Train\03_user\main.py check
& $py -B E:\Mo_Hinh_Train\03_user\main.py camera --camera 0 --weights E:\Mo_Hinh_Train\01_code\models\finetuned_311_train_20261205_072320_513342_UTC.pt --conf 0.35 --class-conf "passingNotes=0.25,rightSideMove=0.35" --device-profile exam_items --object-conf 0.25 --object-imgsz 640 --paper-detector on --save-alert-evidence
& $py -B E:\Mo_Hinh_Train\03_user\main.py demo --video "E:\duong_dan\video_demo.avi" --once --device-profile exam_items --paper-detector on --capture-clean-frames --capture-interval 2.0
& $py -B E:\Mo_Hinh_Train\03_user\main.py predict --source "E:\duong_dan\anh.jpg" --conf 0.45 --iou 0.45

# 2. TESTER (02_test -> 02_test\outputs)
& $py -B E:\Mo_Hinh_Train\02_test\main.py unit
& $py -B E:\Mo_Hinh_Train\02_test\main.py env --profile full
& $py -B E:\Mo_Hinh_Train\02_test\main.py validate --data E:\Mo_Hinh_Train\04_datasets\clean\val_5classes\data.yaml
& $py -B E:\Mo_Hinh_Train\02_test\main.py evaluate --data E:\Mo_Hinh_Train\04_datasets\clean\val_5classes\data.yaml
& $py -B E:\Mo_Hinh_Train\02_test\main.py evaluate --data E:\Mo_Hinh_Train\04_datasets\clean\independent_test_v2_20261205_UTC\data.yaml --independent-test

# 3. CODE / QUẢN LÝ (01_code -> 01_code\outputs)
& $py -B E:\Mo_Hinh_Train\01_code\main.py extract-frames --help          # Tách khung hình sạch khử trùng dHash từ video local -> intake_manifest.json
& $py -B E:\Mo_Hinh_Train\01_code\main.py clean --export-review-manifest "E:\duong_dan\filtered_..." # Cầu nối read-only sang review session
& $py -B E:\Mo_Hinh_Train\01_code\main.py review --help                  # create / gui (Z undo, kéo xem trước, J nhảy pending) / import-yolo / decide / export / check
& $py -B E:\Mo_Hinh_Train\01_code\main.py review import-yolo --help      # Nhập nhãn .txt từ LabelImg/CVAT thành bản nháp pending (approved=false)
& $py -B E:\Mo_Hinh_Train\01_code\main.py prepare --help                 # Lập kế hoạch dataset (chỉ đọc, không copy)
& $py -B E:\Mo_Hinh_Train\01_code\main.py materialize --help             # Vật liệu hóa có kiểm soát (--dry-run mặc định; --execute khóa bởi config + training_data_gate)
& $py -B E:\Mo_Hinh_Train\01_code\main.py delta-plan --help              # Dry-run read-only DELTA-01..06 & hàng đợi rebox DELTA-04 (không sửa 04_datasets/)
& $py -B E:\Mo_Hinh_Train\01_code\main.py finetune-run --help            # Runner fine-tune thống nhất (--check / --execute, hỗ trợ --freeze, --batch, --allow-mosaic, --erasing, ...)
& $py -B E:\Mo_Hinh_Train\01_code\main.py promote --help                 # Cổng promote có kiểm soát GAP-C3 (--dry-run mặc định; --execute có backup & receipt)
& $py -B E:\Mo_Hinh_Train\01_code\main.py train-status --check-lock
& $py -B E:\Mo_Hinh_Train\01_code\main.py audit

# 4. Các launcher gốc ở thư mục root (chỉ kiểm tra/hướng dẫn, không tự train)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --check
E:\Mo_Hinh_Train\LAM_SACH_DATASET.cmd --help
E:\Mo_Hinh_Train\TRAIN_LAI_TU_DAU.cmd --check
E:\Mo_Hinh_Train\TRAIN_200_ANH.cmd --check
```

---

## Các mốc chất lượng mô hình (Wave 1 & Wave 2 — giao thức khóa `imgsz=416, iou=0.7, conf=0.001`)

| Mốc mô hình | Checkpoint (SHA-256 rút gọn) | Tập train | `val_5classes` (`122` ảnh) | `independent_test_v2` (`114` ảnh unseen, `0` rò rỉ) | Trạng thái cổng `GAP-C3` |
|---|---|---|---|---|---|
| **Baseline Pilot** *(mặc định hiện hành)* | `selected_5behaviors_20261022.pt` (`3235b05a`) | `train_pilot_203` | `mAP50 = 9.06%` / `mAP50-95 = 2.28%` | `mAP50 = 3.15%` / `mAP50-95 = 0.83%` | Giữ nguyên làm `selected_model` chờ phê duyệt con người tường minh |
| **Wave 1 Candidate** *(Round 2, `fliplr=0.0`)* | `finetuned_311_train_20261205_072320_513342_UTC.pt` (`af5f4018`) | `curated_v2_upper_body_20261205_UTC` (`311` ảnh) | **`mAP50 = 69.70%`** / **`mAP50-95 = 40.93%`** | **`mAP50 = 39.29%`** / **`mAP50-95 = 27.78%`** (`0` cảnh báo giả trên nhóm bình thường & flicker) | **`QA_PASSED` (`11/12` checks)** — chặn duy nhất ở phê duyệt promote thủ công |
| **Wave 2 Candidate** *(đang triển khai)* | Cập nhật sau `W2-GATE-3` | `curated_v3_upper_body` (`600–900` ảnh offline) | Cập nhật sau đánh giá chính thức | Cập nhật sau đánh giá độc lập `11/11` nhãn | Chờ hoàn tất `W2-GATE-3` & `W2-GATE-4` |

---

## 2 mức nghiệm thu & ranh giới phạm vi (cập nhật 05/12/2026)

| Mức nghiệm thu | Mục tiêu | Trạng thái thực tế |
|---|---|---|
| **Mức 1 — Trình diễn nghiên cứu (NCKH / Demo kỹ thuật)** | Chứng minh quy trình kỹ thuật CPU-only offline, chống rò rỉ dữ liệu, cổng chất lượng độc lập và giao diện demo 11 nhãn có xác nhận cảnh báo | **ĐẠT PHẦN MỀM, KIỂM THỬ (`368+` unittest live PASS) & ỨNG VIÊN WAVE 1 ĐẠT NGƯỠNG ĐỘC LẬP (`39.29%` mAP50 unseen vs mục tiêu `30%`, `0` rò rỉ);** chờ render kiểm tra slide PowerPoint thật (COM) & rehearsal |
| **Mức 2 — Ứng dụng phòng thi thực tế (Production)** | Đủ bằng chứng tin cậy để thử nghiệm hỗ trợ giám thị trong phòng thi thật | **CHƯA ĐẠT (`production_certified = false`).** Còn 4 điều kiện chặn: (1) **chưa có phê duyệt promote tường minh của con người** (`selected_5behaviors_20261022.pt` vẫn giữ làm mặc định theo `GAP-C3`), (2) **lớp khó `passingNotes` trên tập unseen (`14.92%` ở Wave 1)** đang được cải thiện tiếp ở Wave 2 và nên bổ sung thêm ảnh webcam góc thật qua `--capture-clean-frames`, (3) **chưa có bài đo webcam phần cứng thật 90–120 phút** (`0` phiên), và (4) **chưa đóng dứt điểm gốc sự cố Windows `0xEF`** |

- **Đã triển khai trong mã nguồn hiện hành:** nhận diện 5 hành vi (`YOLO11n`, `imgsz=416`, `CPU-only`, `threads=2`), bộ phát hiện phụ vật tra cứu (`yolo11n.pt`, `--device-profile exam_items|exam_clean|handheld|phone`, `--object-imgsz`, `--object-roi-crop on|off` với `camera/object_roi.py` thuần hình học), giám sát giấy thi & giấy nhỏ nghi vấn v3 (`paper_monitor.py` kết hợp `person_boxes`, tương phản/biên cạnh, lọc khung viền/phía trên mốc/mảnh giấy bị tay-bút che cắt, `--desk-roi x1,y1,x2,y2` & tiếp nhận YOLO paper), bộ xác nhận cảnh báo 3 mức (`alerts.py` + `alert_evidence/`), ngưỡng tin cậy riêng từng lớp cho cả 5 hành vi lẫn vật tra cứu (`--class-conf`, hỗ trợ `cell phone`/`cell_phone`, `remote`, `book`), quan sát `session.json` (`paper_detections_per_class`, `confirmed_alerts_by_category`, `desk_roi`, `object_roi_crop`), tách biệt `Head_V1.pt`, chống rò rỉ SHA-256/dHash & catalog `1.406` hash, `offline()` thread-safe, khóa vòng đời huấn luyện `training_lifecycle_lock`, runner thí nghiệm thống nhất `finetune-run` (kèm cờ opt-in `--allow-external-pretrained` và `--allow-mosaic`/`--erasing` vẫn khóa chặt `fliplr=0.0`), cổng chất lượng & promote nghiêm ngặt `GAP-C3`, đánh giá `evaluate --independent-test`, công cụ dữ liệu/duyệt (`extract-frames`, `clean --export-review-manifest`, `review gui`, `review import-yolo`, `materialize`, `delta-plan`).
- **Kiến trúc đề xuất / hướng nghiên cứu mở rộng (CHƯA triển khai):** `ByteTrack`, `Seat Association`, `MediaPipe Pose`, mô hình phân tích chuỗi thời gian đa khung hình (`Temporal Sequence Action Recognition`), bảng điều khiển web `FastAPI/React/MySQL`.

---

## Quy tắc an toàn
- **Không ghi đè nhau:** Mỗi vai trò chỉ ghi vào `outputs/` của chính mình; `04_datasets/` bị khóa chống ghi mặc định.
- **Chống rò rỉ dữ liệu:** Catalog `1.406` hash ảnh bảo vệ nằm tại `01_code\config\catalog\history_catalog_v1.json` (khóa SHA-256); `evaluate --independent-test` kiểm tra trùng lặp SHA-256 với cả `train`/`val` và catalog lịch sử.
- **Cổng train, vật liệu hóa & chọn model an toàn:** `training_enabled`, `dataset_materialization_enabled` và `external_pretrained_allowed` trong `01_code\config\project.json` đều đang là `false`; `selected_model` giữ nguyên Pilot `selected_5behaviors_20261022.pt` (`3235b05a...`) và bị chặn promote tự động bởi `core/quality_gate.py` (`GAP-C3`) nếu không có kết quả test độc lập đạt chuẩn và phê duyệt con người tường minh.
