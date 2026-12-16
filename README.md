# Camera AI — Hỗ trợ Giám thị Phòng thi

Hệ thống nhận diện **11 nhãn giám sát phòng thi** (**5 hành vi thí sinh** bằng `YOLO11n` + **4 nhãn người & vật tra cứu phòng thi** từ bộ phát hiện phụ `yolo11n.pt` + **2 nhãn giám sát giấy thi / giấy nhỏ nghi vấn** qua `paper_monitor` v3) kết hợp **theo dõi đa thí sinh thuần hình học (`SimpleIoUTracker`)** trên ảnh, video và webcam, chạy **CPU-only**, offline hoàn toàn trên ổ `E:`. Chính sách mặc định trong `01_code/config/project.json` khóa `external_pretrained_allowed = false` (chuyển giao tri thức từ checkpoint cục bộ `01_code/models/pretrained/yolo11n.pt` chỉ được bật qua cờ opt-in tường minh `--allow-external-pretrained --init-weights`). AI chỉ đưa dấu hiệu để giám thị xem xét, không tự kết luận gian lận.

---

## Cấu trúc 4 phần đối xứng

```text
E:\Mo_Hinh_Train\
├── 01_code/                      # [1] MÃ NGUỒN, CẤU HÌNH & MODEL
│   ├── config/                   #     Cấu hình hệ thống, registry model (trained_models.json), catalog chống rò rỉ & deps
│   ├── core/                     #     11 module lõi (runtime, models, dataset, evaluation, quality_gate, review, ...)
│   ├── models/                   #     Checkpoint mặc định Pilot (selected_5behaviors_20261022.pt), ứng viên Wave 1/2/3/4B & pretrained/yolo11n.pt
│   ├── outputs/                  #     Kết quả chạy của luồng Code / Quản lý (bị bỏ qua bởi .gitignore trừ runner tracked)
│   ├── scripts/                  #     16 lệnh CLI chi tiết (extract_frames, clean_dataset, materialize, delta_remediation, predict --full-11-labels, run_finetune_experiment, promote_model, ...)
│   └── main.py                   #     Cổng chạy cho Dev / Quản lý
│
├── 02_test/                      # [2] KIỂM THỬ, ĐÁNH GIÁ & BÁO CÁO
│   ├── outputs/                  #     Kết quả chạy của Tester
│   ├── reports/                  #     6 hồ sơ & báo cáo chính thức
│   ├── tests/                    #     512 bài unittest tự động (25 file test_*.py, tự dọn rác)
│   └── main.py                   #     Cổng chạy cho Tester
│
├── 03_user/                      # [3] ỨNG DỤNG NGƯỜI DUNG & TÀI LIỆU
│   ├── camera/                   #     realtime.py (--preset recommended|exam_fast|exam_research, --evasive-detector, --proactive-desk-crop, --paper-veto, --seat-anchor, --cpu-budget-ms, --track-persons, --paper-every-frame, --fast-burst, --desk-motion-trigger, NMS IoU, --class-conf, --object-imgsz, lưu ảnh gốc), mm_red.py (Kênh 2 MM-RED-3of4), proactive_desk.py (G2_torso90@320 [67], Paper-Veto, ProactiveSeatScheduler, ClosedLoopCpuGovernor), fast_burst.py, tracker.py (SimpleIoUTracker + Seat-Anchor), hud.py (#P1/#P2 + E-PROC MM-RED + CPU-GOV + cảnh báo Pilot), alerts.py (FSM 3 mức bất đối xứng theo (track_id, class_name) + alert_evidence/), object_roi.py, paper_monitor.py v3
│   ├── docs/                     #     Tài liệu hoàn chỉnh (reports/ gồm báo cáo cập nhật 06/12/2026 & slides/ gồm SLIDE_UPDATE_GUIDE_20261206.md; giữ nguyên bản gốc 28/11 & 3 .pptx)
│   ├── outputs/                  #     Ảnh/video dự đoán, snapshot HUD, captured_raw/, alert_evidence/ & session.json
│   └── main.py                   #     Cổng chạy cho Người dùng (camera/demo --preset recommended|exam_fast|exam_research, predict --full-11-labels)
│
├── 04_datasets/                  # [4] KHO DỮ LIỆU TRAIN & VALIDATION (CHỈ ĐỌC)
│   ├── clean/                    #     val_5classes/ (122) | train_pilot_203/ | curated_v2..v3c/ | curated_v4_upper_body_20261205_UTC/ (811) | independent_test_v2_20261205_UTC/ (114) | independent_test_v3_20261205_UTC/ (47) | user_confirmed_1820_* | trial_200_*
│   └── raw/                      #     8 nguồn ảnh thô đã kiểm kê (chỉ đọc)
│
├── MO_DEMO_CAMERA_AI.cmd         # Launcher mở nhanh Demo Webcam / Video dự phòng (gom không giới hạn đối số, hỗ trợ --preset recommended|exam_fast|exam_research, cờ Wave 5 & Wave 6, --desk-roi, --class-conf, --save-alert-evidence)
├── LAM_SACH_DATASET.cmd          # Launcher kiểm toán / lọc dữ liệu đầu vào trước duyệt người
├── TRAIN_LAI_TU_DAU.cmd          # [Legacy] Launcher huấn luyện cũ giữ tương thích (ưu tiên dùng 01_code\main.py finetune-run)
├── TRAIN_200_ANH.cmd             # [Legacy] Launcher thí nghiệm chẩn đoán 200 ảnh cũ (ưu tiên dùng 01_code\main.py finetune-run)
└── README.md                     # Hướng dẫn duy nhất của toàn dự án
```

---

## 11 nhãn giám sát phòng thi

### 5 lớp hành vi thí sinh cố định (`YOLO11n` 5 lớp, `imgsz=416`, `fliplr=0.0`)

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
| `0` *(COCO)* | `person` | `Nguoi` | — *(không cảnh báo)* | Ngữ cảnh thí sinh (`100%` trên `363` ảnh thực); đồng thời cung cấp `person_boxes` cho `paper_monitor` v3 và `SimpleIoUTracker` |
| `67` *(COCO)* | `cell phone` | `Dien thoai` | `lookup_item` *(có cảnh báo)* | Điện thoại di động (`46,46%` trên `127` ảnh GT @ `full@640`, có trong cả 4 profile `phone`, `handheld`, `exam_items`, `exam_clean`) |
| `65` *(COCO)* | `remote` | `Thiet bi cam tay` | `lookup_item` *(có cảnh báo)* | Thiết bị cầm tay nhỏ (có trong `handheld` & `exam_items`; **được tắt mặc định trong profile khuyến nghị `exam_clean`** để đạt `0,00%` FAR) |
| `73` *(COCO)* | `book` | `Sach/Tai lieu` | `lookup_item` *(có cảnh báo)* | Sách, vở, tài liệu tra cứu (`17/17`, `F1 83,8%` @ `640`, có trong `exam_items` và `exam_clean`) |
| `900` | `exam_paper` | `Giay thi` | — *(không cảnh báo)* | Tờ đề / bài làm chính trên bàn (`--paper-detector on` hoặc trọng số YOLO tùy chỉnh) |
| `901` | `small_paper_suspect` | `Giay nho nghi van` | `paper_suspect` *(có cảnh báo)* | Tờ giấy nhỏ nghi phao thi trên bàn qua `paper_monitor` v3 (`2,12%` FP thực trên `236` ảnh, **`0/114`** trên tập unseen, `12/12` kịch bản v3 controlled) |

---

## Mở nhanh Demo Camera AI (`MO_DEMO_CAMERA_AI.cmd`)

> **Miễn trừ trách nhiệm:** `AI chỉ hỗ trợ giám thị — không tự kết luận gian lận.` Hệ thống hiện là nguyên mẫu nghiên cứu CPU-only, offline trên ổ `E:` (`production_certified = false`). Nếu phiên chạy đang nạp bản Pilot mặc định `selected_5behaviors_20261022.pt` (`3235b05a`), hệ thống sẽ tự in cảnh báo trên `stderr` và hiển thị nhãn HUD gọn `PILOT 3235b05a` nhắc dùng `--weights` ứng viên mới hoặc thực hiện thủ tục `promote`.

- **Cấu hình khuyến nghị chuẩn (`--preset recommended`):** áp ngay toàn bộ cấu hình đã kiểm chuẩn Wave 3–4B (`device_profile=exam_clean`, `object_detector=on`, `object_imgsz=640`, `object_conf=0.25`, `object_every_n=3`, `object_roi_crop=off`, `paper_detector=on`, `save_alert_evidence=True`, `track_persons=on`) đạt **`52,76 ms/khung` (`18,95 FPS`)** trên CPU-only (mọi cờ truyền tay phía sau vẫn ưu tiên ghi đè preset; khi bỏ `--preset`, giữ nguyên 100% giá trị mặc định `default` tương thích ngược).
- **Cấu hình bắt nhanh vật thể ngắn (`--preset exam_fast`, Wave 5):** giữ nguyên nền tảng `recommended` (`full@640`, `exam_clean`, `threads=2`, `track_persons=on`, `save_alert_evidence=True`) và kích hoạt **6 cơ chế Wave 5 trong `03_user/camera/fast_burst.py`** (`ai_rest_seconds=0.04`, `object_every_n=2`, `object_confirm_frames=2`, `object_confirm_seconds=0.15`, `paper_every_frame=on`, `fast_burst=on`, `desk_motion_trigger=on`) để bắt nhanh điện thoại/sách/tờ phao xuất hiện chỉ `0,3–0,8 giây` mà không làm tăng cảnh báo giả hành vi:
  1. **`DeskMotionTrigger` (`--desk-motion-trigger on`, `0,65 ms` med):** phát hiện chuyển động vùng bàn (`160x80` gray `absdiff`) để đánh thức ngay lượt quét `full@640` ở lượt không định kỳ.
  2. **Localized `320` Burst-Verify + `0.18` Spatial Hysteresis (`--fast-burst on`, `48,27 ms` med — nhanh gấp `2,32x` so với `aux@640` `112,06 ms`):** khi có Hit #1 nghi vấn vật tra cứu, co `ai_rest` xuống `0,01s` (`burst_step = 120,1 ms`, nhanh gấp `8,61x`), cắt khung cục bộ quanh vật thể chạy ở `imgsz=320` và giữ độ nhạy `0.18` chỉ trong vùng lân cận hạt giống; tự động dự phòng về `full@640` sau `1` lượt hụt crop.
  3. **Tách rời giấy thi/tờ phao mỗi lượt AI (`--paper-every-frame on`, `5,43 ms` med):** chạy `paper_monitor` v3 trên mọi lượt AI bằng `cached_persons + safe_beh`, tách riêng cờ `object_evaluated` vs `paper_evaluated` trong FSM `alerts.py` nên không bao giờ tính hụt oan cho `cell phone`/`book`.
  4. **Ngưỡng xác nhận bất đối xứng (`--object-confirm-frames 2 --object-confirm-seconds 0.15`):** chỉ áp cho `lookup_item` & `paper_suspect`, giữ nguyên `behavior` ở `3 khung / 1.0s`.
  5. **`PeakEvidenceBuffer` (`evidence_frame_source='peak_precapture'`):** đệm tối đa `6` khung `TTL=3.0s` và lưu cặp ảnh gốc + HUD của khung Hit sắc nét nhất (`LapVar 534,56` so với Hit #2 bị nhòe `71,48`).
  6. **`TransientSuspectLogger`:** ghi nhật ký kiểm toán các cú nháy 1 khung tự tin cao (`peak_conf >= 0.55`, tối đa `50` bản ghi) vào `session.json` (`fast_object_detection.transient_suspects`) mà **không** phát `CONFIRMED_ALERT`.
  - **Kết quả A/B thực đo trên CPU độc quyền (`threads=2`, `56222036` + `yolo11n exam_clean`, 15 lượt thử/thời lượng qua 3 pha xuất hiện):** `recommended` -> `exam_fast` nâng tỷ lệ xác nhận vật thể xuất hiện **`0,5s–2,0s`** từ **`0,0% -> 100,0% (15/15)`** trên cả `cell phone`, `book` & `small_paper_suspect` (**`0,3s`: `0,0% -> 66,7%`**), đạt `TTFD` trung vị **`0,076s`** và `TTCA` trung vị **`0,260–0,290s`**; giữ **`0`** cảnh báo giả trên stress nháy 1 khung (`phone`/`book`/`paper`), và trên toàn luồng `122` ảnh âm tính thực `val_5classes` chỉ ghi **`2/122` (`1,64%`)** (`{'book': 1, 'small_paper_suspect': 1}`, **`0`** FP `cell phone`, so với `0/122` ở `recommended`).
- **Cấu hình nghiên cứu 2 tầng (`--preset exam_research`, Wave 6 NCKH):** kế thừa nền tảng `exam_fast` (`object_every_n=3`, `fast_burst=on`, `paper_every_frame=on`, `track_persons=on`, `save_alert_evidence=True`) và bổ sung kiến trúc 2 tầng chống gian lận né ngưỡng (liếc lặp ngắn `0,5s`) + tăng recall điện thoại nhỏ trên CPU:
  1. **Tầng 1 (Per-frame, Spatial-Proactive & Governor):**
     - **`Spatial Seat-Anchor` + khử box lồng (`--seat-anchor on`, `tracker.py`):** `containment_dedupe_threshold=0.80` (diệt box người lồng nhau `#P73/#P84`, giữ box có `conf` cao hơn), `min_confirm_hits=2` (chặn ghost 1 khung), EMA tâm ghế `seat_reacquire_ratio=0.45`, `seat_max_missing=30`.
     - **Quét chủ động `G2_torso90 @ 320` + `ProactiveSeatScheduler` (`--proactive-desk-crop on`, `proactive_desk.py`):** ở các lượt không chạy `full@640` và không trong `fast_burst`, xoay vòng công bằng `K=1` ghế/lượt ưu tiên theo độ cũ + tiến trình MM-RED, **khóa cứng `classes=[67]` (`cell phone` duy nhất, tuyệt đối không bật `book=73`)**.
     - **`Paper-Veto` (`--paper-veto on`, `proactive_desk.py`):** lọc HSV + Sobel (`0,36 ms`) chặn báo động nhầm tờ giấy trắng phẳng thành `cell phone` ở `conf < 0.55` trong khi giữ nguyên điện thoại thật.
     - **`ClosedLoopCpuGovernor` (`--cpu-budget-ms 70`, `proactive_desk.py`):** theo dõi EMA độ trễ AI; vượt `70 ms` sẽ tự nhả proactive crop (`shed_proactive`), vượt `1,15x` giãn nhịp `every_n: 3 -> 4` (`throttled`), và tự hồi phục (`normal`) khi về `<= 0,85x`.
     - **Ngưỡng hành vi bất đối xứng mặc định:** `class_conf={'leftSideMove': 0.35, 'rightSideMove': 0.60}` (ghi đè tự do bằng `--class-conf`).
  2. **Tầng 2 — Kênh 2 tuần tự `MM-RED-3of4` (`--evasive-detector on`, `03_user/camera/mm_red.py`):** chạy song song và độc lập với Kênh 1 FSM (`alerts.py` giữ nguyên 100%), dùng bộ phát hiện E-Detector bất biến tự tương quan Markov-1 với chuẩn tái sinh 3-trong-4 có khoảng nghỉ (`p0=0.03`, `g_ref=6`, `threshold_a=47424.0`, `q_sup_3of4 ≈ 0.004630`), cách ly lớp không được quét (`evaluated_classes` + `extra_evaluated_pairs`) để không bao giờ nạp `z_t=0` giả cho `cell phone`, phát sự kiện `EVASIVE_PERIODIC_ALERT` kèm lưu bằng chứng `alert_evidence/` và hiển thị thanh `E-PROC (MM-RED)` + badge `CPU-GOV`/`PROACTIVE` gọn trên HUD (**0 thay đổi pixel khi tắt**).
  - **Kết quả đo kiểm độc lập `W6-GATE-2` (`threads=2`, `cv2.setNumThreads(1)`, `56222036` + `yolo11n`):**
    - **Vật thể nhỏ (`G2_torso90@320 [67]` + `Paper-Veto`):** recall `cell phone` trên `127` ảnh GT tăng `54/127 (42,52%)` → **`77/127 (60,63%, +18,11 pp)`** (`0` TP bị veto nhầm); **`0/15`** FP trên ảnh phòng thi không điện thoại `20261207` (veto chặn sạch `alert_0010_rightSideMove_raw.jpg`); **`+0`** FP `book` trên cả `122` `val_5classes` và `60` `book_hardneg_v3`; `20261206` đạt Phone TP `4/4`, non-phone FP `0/2`; `class_conf` bất đối xứng giảm **`27,78%`** hộp `RSM` (`18 -> 13`) trên `20261207`.
    - **A/B `run_offline_frames` & Tracker:** liếc lặp `0,5s` chu kỳ `10s` (20 chu kỳ @ 8 FPS): `exam_fast` Kênh 1 FSM = **`0%`** trong khi `exam_research` **Kênh 2 MM-RED-3of4 bắt được** (chu kỳ `16`, frame `1203`, `20` renewal hits); nháy điện thoại thật `0,5s` (3 pha `20261206`): bảo toàn **`3/3 (100,0%)`**; tracker chống box lồng + che khuất `15` khung: `tracks_assigned 5 -> 2`, `nested_deduped=23`, `seat1_ids 4 -> 1`.
    - **Chi phí CPU & Governor:** `mm_red.py` tốn **`0,0017 ms`** lõi/khung (`1,662 µs`) và **`0,0104 ms`** `update()` có khóa/trace (`10,416 µs`); `deskCrop@320 [67]` `32,66 ms`, `Paper-Veto` `0,36 ms`; chu kỳ khấu hao chưa điều tiết `exam_research (every_n=3)` đạt **`86,90 ms`** (so với `exam_fast` `64,27 ms`), và `ClosedLoopCpuGovernor (budget=70 ms)` kiểm chứng tự điều tiết `50 ms -> normal (every_n=3)`, `98 ms -> throttled (allow=False, every_n=4)`, `45 ms -> normal`.
- **Lưu ý quan trọng về `--object-roi-crop`:** QA Wave 3 đã kiểm chứng trên ảnh lớp học đông người rằng `--object-roi-crop on` làm tụt recall `cell phone` từ `46,46%` (`59/127`) xuống `7,1–7,9%`. **Luôn giữ mặc định `--object-roi-crop off`** và dùng `full@640` (đã đặt sẵn trong cả `--preset recommended`, `--preset exam_fast` và `--preset exam_research`).
- **Bộ theo dõi đa thí sinh nhẹ (`03_user/camera/tracker.py`) & Bộ xác nhận cảnh báo 3 mức (`alerts.py`):** `SimpleIoUTracker` thuần hình học (`0` thư viện ngoài mới, chi phí `0,10 ms/khung`, hỗ trợ opt-in `--seat-anchor on`) gán mã `#P1`, `#P2`, ... trên HUD khi bật `--track-persons on`; FSM `NORMAL -> SUSPECT -> CONFIRMED_ALERT` (mặc định `3` khung / `1.0s`, cooldown `5.0s`, hỗ trợ `--object-confirm-frames`/`seconds` riêng cho vật tra cứu & giấy nhỏ) khóa trạng thái theo `(track_id, class_name)` để **2 thí sinh khác nhau quay đầu ở 2 khung kế tiếp không cộng dồn nhầm thành 1 cảnh báo giả**, hỗ trợ lưu cặp ảnh gốc + HUD vào `alert_evidence/evidence_manifest.json` kèm thẻ `evidence_frame_source` (`peak_precapture` | `confirm_frame`).
- **Bộ phát hiện phụ (`--object-detector auto|on|off`):** hỗ trợ 4 profile (`exam_clean` khuyến nghị `0,00%` remote FAR; `exam_items` mặc định cũ; `handheld`; `phone`), `--object-imgsz 640`, `--object-every-n 3` (`2` trong `exam_fast`), và `--class-conf` cho cả 5 hành vi lẫn vật tra cứu (`cell_phone`, `remote`, `book`).
- **Giám sát giấy thi & giấy nhỏ nghi vấn v3 (`--paper-detector on|off`):** kết hợp `person_boxes`, lọc áo trắng/chói sáng/mặt bàn sáng/viền khung/tay-bút cắt ngang tờ đề, hỗ trợ vùng mặt bàn `--desk-roi x1,y1,x2,y2`, tách nhịp mỗi lượt AI với `--paper-every-frame on` và tiếp nhận trực tiếp nhãn YOLO paper tùy chỉnh.
- **Quan sát phiên chạy (`session.json`):** ghi đầy đủ `preset`, `pilot_checkpoint_warning`, `person_tracking`, `fast_object_detection`, `mm_red`, `proactive_desk`, `cpu_governor`, `ai_detections_per_class`, `object_detections_per_class`, `paper_detections_per_class`, `confirmed_alerts_by_category`, `class_conf`, `object_imgsz`, `object_roi_crop`, `desk_roi`, `alert_confirmation`, `object_detector` và `paper_detector`.
- **Chuyển tiếp không giới hạn đối số:** `MO_DEMO_CAMERA_AI.cmd` đã thay `%3..%9` bằng vòng `:collect_extra` + `shift` thuần ASCII, chuyển trọn vẹn mọi chuỗi tham số dài có dấu ngoặc kép (`,`, `=`).

```powershell
# Xem hướng dẫn đầy đủ (không mở webcam)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --help

# Kiểm tra checkpoint, bộ phát hiện phụ, SHA-256 và cấu hình CPU (không mở webcam)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --check

# KHUYẾN NGHỊ NGHIÊN CỨU NCKH 2 TẦNG (Wave 6 --preset exam_research: MM-RED-3of4 + G2_torso90@320 [67] + Paper-Veto + Seat-Anchor + CPU Governor)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --camera 0 --preset exam_research --weights E:\Mo_Hinh_Train\01_code\models\finetuned_811_train_20261205_233133_043839_UTC.pt

# KHUYẾN NGHỊ BẮT NHANH (Wave 5 --preset exam_fast: 100% ở 0.5–2.0s, TTCA 0.26–0.29s, peak_precapture)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --camera 0 --preset exam_fast --weights E:\Mo_Hinh_Train\01_code\models\finetuned_811_train_20261205_233133_043839_UTC.pt

# KHUYẾN NGHỊ TIẾT KIỆM CPU (Wave 3–4B --preset recommended: ~18.95 FPS CPU, 0/122 FAR val_5classes)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --camera 0 --preset recommended --weights E:\Mo_Hinh_Train\01_code\models\finetuned_811_train_20261205_233133_043839_UTC.pt

# Tùy chỉnh thêm vùng mặt bàn (--desk-roi) và ngưỡng riêng từng lớp (--class-conf; luôn bọc ngoặc kép quanh giá trị có , hoặc =)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --camera 0 --preset recommended --weights E:\Mo_Hinh_Train\01_code\models\finetuned_811_train_20261205_233133_043839_UTC.pt --conf 0.35 --class-conf "passingNotes=0.25,cell_phone=0.22" --desk-roi "0.05,0.40,0.95,1.0"

# Hoặc truyền tường minh toàn bộ cờ tương đương preset (giữ --object-roi-crop off!)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --camera 0 --weights E:\Mo_Hinh_Train\01_code\models\finetuned_811_train_20261205_233133_043839_UTC.pt --conf 0.35 --device-profile exam_clean --object-detector on --object-imgsz 640 --object-conf 0.25 --object-every-n 3 --object-roi-crop off --paper-detector on --track-persons on --save-alert-evidence

# Chạy chế độ VIDEO DEMO DỰ PHÒNG (luôn hiện nhãn "NGUON: VIDEO DEMO DU PHONG", không mở webcam)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --video "E:\duong_dan\video_demo.avi" --once --preset recommended --weights E:\Mo_Hinh_Train\01_code\models\finetuned_811_train_20261205_233133_043839_UTC.pt --capture-clean-frames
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
$w4b = 'E:\Mo_Hinh_Train\01_code\models\finetuned_811_train_20261205_233133_043839_UTC.pt'

# 1. NGƯỜI DÙNG (03_user -> 03_user\outputs)
& $py -B E:\Mo_Hinh_Train\03_user\main.py check
& $py -B E:\Mo_Hinh_Train\03_user\main.py camera --camera 0 --preset exam_research --weights $w4b
& $py -B E:\Mo_Hinh_Train\03_user\main.py camera --camera 0 --preset exam_fast --weights $w4b
& $py -B E:\Mo_Hinh_Train\03_user\main.py camera --camera 0 --preset recommended --weights $w4b
& $py -B E:\Mo_Hinh_Train\03_user\main.py demo --video "E:\duong_dan\video_demo.avi" --once --preset recommended --weights $w4b --capture-clean-frames --capture-interval 2.0
& $py -B E:\Mo_Hinh_Train\03_user\main.py predict --source "E:\duong_dan\anh.jpg" --weights $w4b --conf 0.45 --iou 0.45
& $py -B E:\Mo_Hinh_Train\03_user\main.py predict --source "E:\duong_dan\anh.jpg" --weights $w4b --full-11-labels

# Đánh giá A/B 3 video phòng thi thật (V1 bình thường / V2 liếc lặp 0.5s / V3 nháy điện thoại 0.5s) -> bảng Ablation Markdown + JSON
& $py -B E:\Mo_Hinh_Train\01_code\outputs\team5_wave6_20261209_053200_UTC\qa\evaluate_real_exam_videos.py --v1-normal "E:\duong_dan\v1_normal.mp4" --v2-micro-peek "E:\duong_dan\v2_micro_peek.mp4" --v3-phone-flash "E:\duong_dan\v3_phone_flash.mp4" --weights $w4b --out-dir E:\Mo_Hinh_Train\02_test\outputs\ablation_real_videos

# 2. TESTER (02_test -> 02_test\outputs)
& $py -B E:\Mo_Hinh_Train\02_test\main.py unit
& $py -B E:\Mo_Hinh_Train\02_test\main.py env --profile full
& $py -B E:\Mo_Hinh_Train\02_test\main.py validate --data E:\Mo_Hinh_Train\04_datasets\clean\val_5classes\data.yaml
& $py -B E:\Mo_Hinh_Train\02_test\main.py evaluate --data E:\Mo_Hinh_Train\04_datasets\clean\val_5classes\data.yaml --weights $w4b
& $py -B E:\Mo_Hinh_Train\02_test\main.py evaluate --data E:\Mo_Hinh_Train\04_datasets\clean\independent_test_v2_20261205_UTC\data.yaml --weights $w4b --independent-test
& $py -B E:\Mo_Hinh_Train\02_test\main.py evaluate --data E:\Mo_Hinh_Train\04_datasets\clean\independent_test_v3_20261205_UTC\data.yaml --weights $w4b --independent-test

# 3. CODE / QUẢN LÝ (01_code -> 01_code\outputs)
& $py -B E:\Mo_Hinh_Train\01_code\main.py extract-frames --help          # Tách khung hình sạch khử trùng dHash từ video local -> intake_manifest.json
& $py -B E:\Mo_Hinh_Train\01_code\main.py clean --export-review-manifest "E:\duong_dan\filtered_..." # Cầu nối read-only sang review session
& $py -B E:\Mo_Hinh_Train\01_code\main.py review --help                  # create / gui (Z undo, kéo xem trước, J nhảy pending) / import-yolo / decide / export / check
& $py -B E:\Mo_Hinh_Train\01_code\main.py review import-yolo --help      # Nhập nhãn .txt từ LabelImg/CVAT thành bản nháp pending (approved=false)
& $py -B E:\Mo_Hinh_Train\01_code\main.py prepare --help                 # Lập kế hoạch dataset (chỉ đọc, không copy)
& $py -B E:\Mo_Hinh_Train\01_code\main.py materialize --help             # Vật liệu hóa có kiểm soát (--dry-run mặc định; --execute khóa bởi config + training_data_gate)
& $py -B E:\Mo_Hinh_Train\01_code\main.py delta-plan --help              # Dry-run read-only DELTA-01..06 & hàng đợi rebox DELTA-04 (không sửa 04_datasets/)
& $py -B E:\Mo_Hinh_Train\01_code\main.py finetune-run --help            # Runner fine-tune thống nhất (--check / --execute, hỗ trợ --freeze, --batch, --allow-mosaic, --erasing, ...)
& $py -B E:\Mo_Hinh_Train\01_code\main.py promote --help                 # Cổng promote có kiểm soát GAP-C3 (--dry-run mặc định; --execute cần phê duyệt con người)
& $py -B E:\Mo_Hinh_Train\01_code\main.py train-status --check-lock --strict
& $py -B E:\Mo_Hinh_Train\01_code\main.py audit

# 4. Vệ sinh kho an toàn (--dry-run mặc định, 100% chỉ đọc, không tự xóa)
& $py -B E:\Mo_Hinh_Train\01_code\outputs\team5_wave4b_20261205_224500_UTC\docs\cleanup_workspace_plan.py --dry-run

# 5. Các launcher gốc ở thư mục root (chỉ kiểm tra/hướng dẫn, không tự train)
E:\Mo_Hinh_Train\MO_DEMO_CAMERA_AI.cmd --check
E:\Mo_Hinh_Train\LAM_SACH_DATASET.cmd --help
E:\Mo_Hinh_Train\TRAIN_LAI_TU_DAU.cmd --check    # [Legacy] Ưu tiên 01_code\main.py finetune-run
E:\Mo_Hinh_Train\TRAIN_200_ANH.cmd --check       # [Legacy] Ưu tiên 01_code\main.py finetune-run
```

---

## So sánh 5 thế hệ mô hình (giao thức khóa `imgsz=416, iou=0.7, conf=0.001, fliplr=0.0, CPU`)

| Thế hệ mô hình | Checkpoint (SHA-256 rút gọn) | Tập train | `val_5classes` (`122` ảnh) | `independent_test_v2` (`114` unseen, `0` rò rỉ) | `independent_test_v3` (`47` đa miền: `A1` phòng mới / `BIWI` người mới) | Trạng thái cổng `GAP-C3` |
|---|---|---|---|---|---|---|
| **Baseline Pilot** *(mặc định hiện hành)* | `selected_5behaviors_20261022.pt` (`3235b05a`) | `train_pilot_203` (`75`) | `9.06%` / `2.28%` | `3.15%` / `0.83%` | `7.92%` (`A1 32.49%` / `BIWI 6.42%`) | Giữ nguyên làm `selected_model` chờ con người ký duyệt |
| **Wave 1** *(Round 2)* | `finetuned_311_train_20261205_072320_513342_UTC.pt` (`af5f4018`) | `curated_v2` (`311`) | `69.70%` / `40.93%` | `39.29%` / `27.78%` | `59.29%` (`A1 55.41%` / `BIWI 73.92%`) | `QA_PASSED` (`11/12`) |
| **Wave 2B** *(ep 13)* | `finetuned_733_train_20261205_120616_957922_UTC.pt` (`247fba87`) | `curated_v3b` (`733`) | `72.24%` / `41.03%` | `38.51%` / `26.34%` (`PN R=47.8%`) | `64.37%` (`A1 94.50%` / `BIWI 76.65%`) | `QA_PASSED` (`11/12`) |
| **Wave 3 `best.pt`** *(ep 2)* | `finetuned_712_train_20261205_155457_993959_UTC.pt` (`1abd3dc2`) | `curated_v3c` (`712`) | **`73.22%`** / **`41.32%`** | `39.76%` / `28.74%` (`last 70d9f26a`: `40.43%`/`30.11%`) | `64.28%` (`A1 81.17%` / `BIWI 79.05%`) | `QA_PASSED` (`11/12`) |
| **Wave 4B `best.pt`** *(ep 8, **KHUYẾN NGHỊ #1**)* | `finetuned_811_train_20261205_233133_043839_UTC.pt` (`56222036`) | `curated_v4` (`811`, `0` rò rỉ) | `71.52%` / `40.12%` (`PN 95.69%`, `LSM 87.31%`) | **`41.43%`** / **`30.93%`** (`P=50.31%, R=40.44%, PN 14.20%`) | **`97.66%`** / `95.76%` (**`A1 99.50%`** / **`BIWI 96.82%`**) | **`QA_PASSED` (`11/12`)** — `promote --dry-run` fail-closed EXIT `2` chờ duyệt người |

- **Đánh đổi trung thực giữa Wave 4B `56222036` và Wave 3 `1abd3dc2`:** Wave 4B `56222036` là **checkpoint đã đăng ký đầu tiên vượt đồng thời cả `41%` mAP50 (`41,43%`) và `30%` mAP50-95 (`30,93%`)** trên tập unseen chính `independent_test_v2` (`+1,67 pp / +2,20 pp` so với W3), đạt **`99,50%`** trên nhóm hoàn toàn mới cả người lẫn phòng (`A1`, `9` ảnh) và **`96,82%`** trên người mới BIWI (`38` ảnh, cùng phòng lab ETH). Đổi lại: thấp hơn `-1,70 pp` trên tập chọn mẫu `val_5classes` (`71,52%` vs `73,22%`), và trên `independent_test_v2` tăng mạnh precision (`50,31%` vs `36,53%`) nhưng recall tổng thấp hơn (`40,44%` vs `51,33%`).
- **Tài liệu bổ sung mới nhất (06/12/2026):**
  - Báo cáo cập nhật đầy đủ: `03_user/docs/reports/BAO_CAO_TONG_HOP_CAP_NHAT_20261206.md` *(giữ nguyên báo cáo lịch sử 28/11)*.
  - Hướng dẫn cập nhật thủ công 3 bộ slide: `03_user/docs/slides/SLIDE_UPDATE_GUIDE_20261206.md` *(giữ nguyên 3 tệp `.pptx` gốc)*.
  - Hướng dẫn người dùng phê duyệt `GAP-C3`: `01_code/outputs/team5_wave4b_20261205_224500_UTC/training/HUMAN_PROMOTION_APPROVAL_GUIDE.md`.

---

## 2 mức nghiệm thu & ranh giới phạm vi (cập nhật 06/12/2026)

| Mức nghiệm thu | Mục tiêu | Trạng thái thực tế |
|---|---|---|
| **Mức 1 — Trình diễn nghiên cứu (NCKH / Demo kỹ thuật)** | Chứng minh quy trình kỹ thuật CPU-only offline, chống rò rỉ dữ liệu, cổng chất lượng độc lập và giao diện demo 11 nhãn có tracking, xác nhận cảnh báo, bắt nhanh vật thể ngắn & phát hiện gian lận liếc lặp né ngưỡng | **ĐẠT PHẦN MỀM, KIỂM THỬ (`512` unittest live = `465 + 25 + 22`, `42/42` file live chuẩn Ponytail `0 >=70L` & `0` trùng tên hàm, `--preset recommended` `52,76 ms/khung` `~18,95 FPS`, `--preset exam_fast` `100%` xác nhận ở `0,5–2,0s`, `--preset exam_research` nâng recall điện thoại nhỏ `42,52% -> 60,63%` `+18,11 pp`, `0/15` FP `20261207`, `+0` book FP, bắt liếc lặp `0,5s` qua MM-RED-3of4 `0,0017 ms` lõi/khung, bảo toàn `3/3` phone flash) & ỨNG VIÊN WAVE 4B ĐẠT KỶ LỤC UNSEEN (`41,43%` mAP50 / `30,93%` mAP50-95 trên `ind_v2`, `97,66%` trên `ind_v3`, `0` rò rỉ);** chờ người thuyết trình áp dụng `SLIDE_UPDATE_GUIDE_20261206.md` lên bản sao PowerPoint & rehearsal |
| **Mức 2 — Ứng dụng phòng thi thực tế (Production)** | Đủ bằng chứng tin cậy để thử nghiệm hỗ trợ giám thị trong phòng thi thật | **CHƯA ĐẠT (`production_certified = false`).** Còn 4 điều kiện chặn: (1) **chưa có phê duyệt promote tường minh của con người** (`selected_5behaviors_20261022.pt` vẫn giữ làm mặc định theo `GAP-C3` — xem `HUMAN_PROMOTION_APPROVAL_GUIDE.md`), (2) **lớp khó `passingNotes` trên tập unseen (`14,20%`, `R=30,4%` ở Wave 4B — `GAP-D1`)** vẫn cần bổ sung ảnh trao giấy webcam góc phòng thi thật qua `--capture-clean-frames` hoặc nguồn Luồng B đã duyệt, (3) **chưa có bài đo webcam phần cứng thật liên tục 90–120 phút** (`0` phiên), và (4) **chưa đóng dứt điểm gốc sự cố Windows `0xEF`** |

- **Đã triển khai trong mã nguồn hiện hành (`42/42` file live):** nhận diện 5 hành vi (`YOLO11n`, `imgsz=416`, `CPU-only`, `threads=2`), bộ phát hiện phụ vật tra cứu (`yolo11n.pt`, `--device-profile exam_clean|exam_items|handheld|phone`, `--object-imgsz 640`, `--object-every-n 3|2`, `--object-roi-crop off` mặc định với `camera/object_roi.py`), giám sát giấy thi & giấy nhỏ nghi vấn v3 (`paper_monitor.py`, `--desk-roi`, `--paper-every-frame on|off`, `2,12%` FP thực / `0/114` unseen), mô-đun bắt nhanh vật thể Wave 5 (`camera/fast_burst.py`: `DeskMotionTrigger`, `BurstVerifyController` crop `320` + Spatial Hysteresis `0.18` + fallback `full@640`, `PeakEvidenceBuffer` `peak_precapture`, `TransientSuspectLogger`), kiến trúc nghiên cứu 2 tầng Wave 6 (`camera/mm_red.py`: Kênh 2 `MMRed3of4Detector` gapped-renewal + `E-PROC` HUD; `camera/proactive_desk.py`: `build_torso90_desk_crop` khóa `classes=[67]`, `is_paper_veto_detection`, `ProactiveSeatScheduler`, `ClosedLoopCpuGovernor`), theo dõi đa thí sinh nhẹ thuần hình học (`camera/tracker.py` `SimpleIoUTracker` + opt-in `Spatial Seat-Anchor` & khử box lồng `containment_dedupe_threshold=0.80`, `--track-persons on|off`, `--seat-anchor on|off`, `#P1/#P2` trên `hud.py`), bộ xác nhận cảnh báo 3 mức bất đối xứng theo `(track_id, class_name)` (`alerts.py` + `alert_evidence/`), chế độ 1 cờ `--preset recommended`, `--preset exam_fast` & `--preset exam_research` kèm cảnh báo Pilot `3235b05a` (`stderr` + HUD), dự đoán ảnh/video rời đủ 11 nhãn (`predict --full-11-labels`), `MO_DEMO_CAMERA_AI.cmd` chuyển tiếp vô hạn đối số (`:collect_extra` + `shift`), ngưỡng tin cậy riêng từng lớp (`--class-conf`), tách biệt `Head_V1.pt`, chống rò rỉ 8 hướng dihedral (`PIL+CV2`) & catalog `1.406` hash, `offline()` thread-safe, khóa vòng đời huấn luyện `training_lifecycle_lock`, runner `finetune-run`, cổng chất lượng & promote `GAP-C3`, công cụ dữ liệu/duyệt (`extract-frames`, `clean --export-review-manifest`, `review gui`, `review import-yolo`, `materialize`, `delta-plan`) và công cụ dọn kho `--dry-run` (`cleanup_workspace_plan.py`).
- **Kiến trúc đề xuất / hướng nghiên cứu mở rộng (CHƯA triển khai):** `ByteTrack` (hiện triển khai `SimpleIoUTracker` + `Spatial Seat-Anchor` thuần hình học gọn nhẹ), `MediaPipe Pose`, mô hình phân tích chuỗi thời gian đa khung hình (`Temporal Sequence Action Recognition`), bảng điều khiển web `FastAPI/React/MySQL`.

---

## Quy tắc an toàn
- **Không ghi đè nhau:** Mỗi vai trò chỉ ghi vào `outputs/` của chính mình; `04_datasets/` bị khóa chống ghi mặc định.
- **Chống rò rỉ dữ liệu:** Catalog `1.406` hash ảnh bảo vệ nằm tại `01_code\config\catalog\history_catalog_v1.json` (khóa SHA-256); `evaluate --independent-test` kiểm tra trùng lặp SHA-256 với cả `train`/`val` và catalog lịch sử.
- **Cổng train, vật liệu hóa & chọn model an toàn:** `training_enabled`, `dataset_materialization_enabled` và `external_pretrained_allowed` trong `01_code\config\project.json` đều đang là `false`; `selected_model` giữ nguyên Pilot `selected_5behaviors_20261022.pt` (`3235b05a...`) và bị chặn promote tự động bởi `core/quality_gate.py` (`GAP-C3`) nếu không có kết quả test độc lập đạt chuẩn và phê duyệt con người tường minh.
