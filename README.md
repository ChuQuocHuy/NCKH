# Camera AI — Hỗ trợ Giám thị Phòng thi

Hệ thống nhận diện **5 hành vi thí sinh** trên ảnh, video và webcam bằng `YOLO11n` (chạy **CPU-only**, offline trên ổ `E:`). AI chỉ đưa dấu hiệu để giám thị xem xét, không tự kết luận gian lận.

---

## Cấu trúc 4 phần đối xứng

```text
E:\Mo_Hinh_Train\
├── 01_code/                      # [1] MÃ NGUỒN, CẤU HÌNH & MODEL
│   ├── config/                   #     Cấu hình hệ thống, catalog chống rò rỉ & deps
│   ├── core/                     #     9 module lõi (runtime, models, dataset, review, ...)
│   ├── models/                   #     Checkpoint chuẩn (selected_5behaviors_20261022.pt)
│   ├── outputs/                  #     Kết quả chạy của luồng Code / Quản lý
│   ├── scripts/                  #     8 lệnh CLI chi tiết
│   └── main.py                   #     Cổng chạy cho Dev / Quản lý
│
├── 02_test/                      # [2] KIỂM THỬ, ĐÁNH GIÁ & BÁO CÁO
│   ├── outputs/                  #     Kết quả chạy của Tester
│   ├── reports/                  #     6 hồ sơ & báo cáo chính thức
│   ├── tests/                    #     111 bài unittest tự động (tự dọn rác sau khi chạy)
│   └── main.py                   #     Cổng chạy cho Tester
│
├── 03_user/                      # [3] ỨNG DỤNG NGƯỜI DÙNG & TÀI LIỆU
│   ├── camera/                   #     Mô-đun chạy webcam realtime
│   ├── docs/                     #     Tài liệu hoàn chỉnh (reports/ & slides/)
│   ├── outputs/                  #     Ảnh/video dự đoán & log camera của người dùng
│   └── main.py                   #     Cổng chạy cho Người dùng
│
├── 04_datasets/                  # [4] KHO DỮ LIỆU TRAIN & VALIDATION (CHỈ ĐỌC)
│   ├── clean/                    #     val_5classes/ | train_pilot_203/ | incoming/
│   └── raw/                      #     smart_invigilator_v4/ | cctv_fraud_v7/
│
└── README.md                     # Hướng dẫn duy nhất của toàn dự án
```

---

## 5 lớp hành vi cố định

| ID | Tên lớp | Ý nghĩa |
|---:|---|---|
| `0` | `backwardMove` | Quay ra đằng sau |
| `1` | `correctPosture` | Tư thế làm bài bình thường |
| `2` | `leftSideMove` | Quay / nghiêng trái *(theo người được quan sát)* |
| `3` | `passingNotes` | Trao / chuyển giấy |
| `4` | `rightSideMove` | Quay / nghiêng phải *(theo người được quan sát)* |

---

## Lệnh chạy nhanh (PowerShell)

```powershell
$py = 'E:\Mo_Hinh_Train\.venv\Scripts\python.exe'

# 1. NGƯỜI DÙNG (03_user -> 03_user\outputs)
& $py -B E:\Mo_Hinh_Train\03_user\main.py check
& $py -B E:\Mo_Hinh_Train\03_user\main.py camera --camera 0
& $py -B E:\Mo_Hinh_Train\03_user\main.py predict --source E:\duong_dan\anh.jpg

# 2. TESTER (02_test -> 02_test\outputs)
& $py -B E:\Mo_Hinh_Train\02_test\main.py unit
& $py -B E:\Mo_Hinh_Train\02_test\main.py env --profile full
& $py -B E:\Mo_Hinh_Train\02_test\main.py validate --data E:\Mo_Hinh_Train\04_datasets\clean\val_5classes\data.yaml
& $py -B E:\Mo_Hinh_Train\02_test\main.py evaluate --data E:\Mo_Hinh_Train\04_datasets\clean\val_5classes\data.yaml

# 3. CODE / QUẢN LÝ (01_code -> 01_code\outputs)
& $py -B E:\Mo_Hinh_Train\01_code\main.py review --help
& $py -B E:\Mo_Hinh_Train\01_code\main.py prepare --help
& $py -B E:\Mo_Hinh_Train\01_code\main.py train
& $py -B E:\Mo_Hinh_Train\01_code\main.py audit
```

## Quy tắc an toàn
- **Không ghi đè nhau:** Mỗi vai trò chỉ ghi vào `outputs/` của chính mình; `04_datasets/` bị khóa chống ghi.
- **Chống rò rỉ dữ liệu:** Catalog 1.406 hash ảnh bảo vệ nằm tại `01_code\config\catalog\history_catalog_v1.json` (khóa SHA256).
- **Cổng train an toàn:** `training_enabled` và `dataset_materialization_enabled` trong `01_code\config\project.json` đang là `false`.
