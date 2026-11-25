# Kết quả train thử V3 → AI-Proctor

Ngày báo cáo: 19/10/2026, giờ Việt Nam. Các tên run dùng UTC.

Đã hoàn tất **82/120 epoch**; checkpoint tốt nhất ở **epoch 52**, chọn theo fitness mAP@0.5:0.95 của Ultralytics. Hệ thống dừng sớm khi 30 epoch liên tiếp không cải thiện hoặc hoàn tất giới hạn 120 epoch.

YOLO11n khởi tạo ngẫu nhiên, pretrained=False, CPU, imgsz=416, batch=4, AdamW. Không lật ảnh và không mosaic. Lượt train có một lần dừng do callback ghi tiến độ; đã sửa và tiếp tục từ checkpoint của chính lượt train đó, không dùng trọng số pretrained bên ngoài.

Đã đối chiếu số epoch bằng results.csv: 1 epoch trước khôi phục + 81 epoch tiếp tục = 82 epoch thực sự. Lần validation checkpoint cuối không được tính là một epoch train; bộ đếm callback cuối đã được chuẩn hóa theo CSV.

**Dữ liệu của lượt này:** train 75 ảnh / 120 box (70 V3 + 5 CCTV), validation 122 ảnh / 221 box (toàn bộ AI-Proctor đã duyệt), tách theo nguồn/cảnh. Kho train kết hợp 197 ảnh không phải số ảnh đưa vào lượt pilot này. Sáu ảnh CCTV còn lại chỉ để chẩn đoán, không phải final test đủ 5 lớp.

## Validation dùng chọn checkpoint

- Precision theo cách tổng hợp của Ultralytics: 0.1266.
- Recall theo cách tổng hợp của Ultralytics: 0.3059.
- mAP@0.5: **0.0906**.
- mAP@0.5:0.95: **0.0228**.

Các chỉ số này là validation đã dùng chọn best.pt; không phải độ chính xác của cả hệ thống, không phải xác suất một người gian lận và không phải kết quả final test chưa từng xem.

| Nhãn | Precision | Recall | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|
| backwardMove | 0.0568 | 0.5455 | 0.0473 | 0.0096 |
| correctPosture | 0.0823 | 0.2955 | 0.0779 | 0.0377 |
| leftSideMove | 0.2588 | 0.2000 | 0.1518 | 0.0238 |
| passingNotes | 0.0296 | 0.0294 | 0.0079 | 0.0011 |
| rightSideMove | 0.2056 | 0.4590 | 0.1683 | 0.0419 |

## Kiểm tại confidence cố định 0,25

Ghép dự đoán và nhãn cùng lớp theo confidence giảm dần, mỗi nhãn chỉ ghép một lần, IoU ≥ 0,5; NMS IoU=0,7. Precision/recall ở đây được cộng từ TP/FP/FN, khác cách chọn điểm trên đường cong của bảng Ultralytics ở trên.

| Tập | Ảnh | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Validation AI-Proctor | 122 | 26 | 214 | 195 | 0.1083 | 0.1176 |
| Chẩn đoán CCTV (2 lớp) | 6 | 2 | 5 | 10 | 0.2857 | 0.1667 |

Chi tiết trên validation AI-Proctor:

| Nhãn | GT box | TP | FP | FN |
|---|---:|---:|---:|---:|
| backwardMove | 22 | 4 | 93 | 18 |
| correctPosture | 44 | 5 | 53 | 39 |
| leftSideMove | 60 | 5 | 8 | 55 |
| passingNotes | 34 | 0 | 15 | 34 |
| rightSideMove | 61 | 12 | 45 | 49 |

Ở confidence 0,25, passingNotes có 0 TP / 34 GT box; không được nói rằng model phát hiện ổn định hành vi trao giấy.
Phân nhóm 214 dự đoán sai: {'weak_localization': 93, 'wrong_class': 117, 'no_substantial_gt_overlap': 3, 'duplicate_same_class': 1}. Nhóm wrong_class có IoU đủ nhưng sai nhãn; weak_localization có IoU từ 0,1 đến dưới 0,5 với nhãn gần nhất.
Đã xem overlay AP-AP05-03 và AP-AP07-05: có dự đoán sai nhãn trao giấy và box khoanh thiếu đầu/phạm vi người. Đây là lỗi của dự đoán, chưa đủ căn cứ kết luận toàn bộ nhãn nguồn bị sai.
Thời gian forward trung bình do predictor đo trên validation: 25.4 ms/ảnh, batch=4, imgsz=416, CPU 4 threads. Số này không phải FPS webcam đầu-cuối và không đo độ ổn định một buổi thi.

## Ý nghĩa và bước tiếp theo

Đây là một phép thử học sang nguồn khác trong điều kiện ít người/phòng và số box train từng lớp còn ít (đặc biệt passingNotes chỉ 10 box). Kết quả chưa đủ bằng chứng để triển khai webcam hoặc kết luận đã nhận diện ổn định đủ 5 hành vi. Không tăng epoch vô hạn để thay thế dữ liệu đa dạng.

Tiếp theo ưu tiên bổ sung tình huống trao giấy và quay sau đa dạng người/phòng/góc máy, thống nhất box bao đầu/thân trên/tay, và giữ validation riêng. Cần bổ sung nguồn đánh giá đủ 5 lớp độc lập trước khi train toàn bộ kho kết hợp để công bố chất lượng. Các ROI mới và khung cùng cảnh vẫn có tương quan, không coi là các tình huống độc lập.

Dữ liệu nguồn và bản xuất được kiểm hash sau đánh giá, không thay đổi. Chưa triển khai model vào webcam.

Best weights: `E:\Mo_Hinh_Train\runs\pilot_V3_train_AP_val_20261019_152515_UTC\weights\best.pt`.
Nhật ký từng epoch: `E:\Mo_Hinh_Train\runs\pilot_V3_train_AP_val_20261019_152515_UTC\results.csv`.
Đánh giá chi tiết và overlay GT xanh / dự đoán đỏ: `E:\Mo_Hinh_Train\bo_du_lieu_sach_5_nhan\ghep_V3_20261019_151016_UTC\danh_gia_conf025`.
Hiện có 203 mẫu ảnh sạch / 353 box, kho kết hợp 197 ảnh và 6 ảnh chẩn đoán. Các cấu hình nguồn khác nhau dùng vai trò split khác nhau, không trộn chỉ số hai cấu hình thành một test độc lập.
