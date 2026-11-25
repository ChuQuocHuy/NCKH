# Báo cáo chọn checkpoint

Ngày UTC: 2026-10-22T09:15:08.388550+00:00. Kiểm tra 8 best.pt nguồn; đánh giá 7 model tương thích thành công.

## Giao thức

- Cùng 122 ảnh AI-Proctor / 221 bbox lấy đúng danh sách validation so_sanh_V3_Pilot. Không sửa ảnh/nhãn. Bản sao byte-identical trong `E:\Mo_Hinh_Train\CAMERA_AI_CLEAN\datasets\evaluation_AP_20261022` để cache không ghi vào nguồn.
- imgsz=416, conf=0.001, iou=0.7, device=cpu, batch=4, workers=0; rect=True, max_det=300, half=False, augment=False; seed=42; 4 CPU threads. Chi tiết phiên bản/hash trong EVALUATION_PROTOCOL.json.
- Precision/Recall là điểm vận hành Ultralytics chọn từ đường cong F1, không phải Precision/Recall cố định ở conf=0.001. conf=0.001 là ngưỡng thu thập detection để tính AP.
- Xếp hạng giảm dần mAP50-95; hòa thì mAP50 rồi recall. Không dùng ngày tạo.
- Đây là validation để chọn mô hình, đã dùng chọn checkpoint/pilot; KHÔNG phải test độc lập.

## Checkpoint / tương thích

| Checkpoint | Tải được | nc / tên theo ID | Đưa vào so sánh | Trùng train/val exact | Ứng viên cùng gốc |
|---|---|---|---|---:|---:|
| pilot_V3_train_AP_val_20261019_152515_UTC | True | 5 / backwardMove, correctPosture, leftSideMove, passingNotes, rightSideMove | True | 0 | 0 |
| train_head_v1 | True | 3 / looking-back, looking-left, looking-right | False | 80 | 0 |
| train_test | True | 5 / backwardMove, correctPosture, leftSideMove, passingNotes, rightSideMove | True | Chưa xác định lịch sử | 108 trên train hiện tại (không chứng minh lịch sử) |
| train_v1_5labels | True | 5 / backwardMove, correctPosture, leftSideMove, passingNotes, rightSideMove | True | Chưa xác định lịch sử | 108 trên train hiện tại (không chứng minh lịch sử) |
| train_v2_aug | True | 5 / backwardMove, correctPosture, leftSideMove, passingNotes, rightSideMove | True | 0 | 0 |
| train_v3_all | True | 5 / backwardMove, correctPosture, leftSideMove, passingNotes, rightSideMove | True | 0 | 0 |
| train_v4_pilot_20261017_194418_192366_UTC | True | 5 / backwardMove, correctPosture, leftSideMove, passingNotes, rightSideMove | True | 12 | 0 |
| train_v4_pilot_20261017_194418_192366_UTC_nbs4 | True | 5 / backwardMove, correctPosture, leftSideMove, passingNotes, rightSideMove | True | 12 | 0 |

## Xếp hạng số đo trên validation

| Hạng | Model | Precision | Recall | mAP50 | mAP50-95 | Đủ điều kiện chọn tham chiếu |
|---:|---|---:|---:|---:|---:|---|
| 1 | train_v4_pilot_20261017_194418_192366_UTC_nbs4 | 0.541716 | 0.156767 | 0.170333 | 0.109837 | False |
| 2 | train_v4_pilot_20261017_194418_192366_UTC | 0.908812 | 0.040909 | 0.060163 | 0.030747 | False |
| 3 | pilot_V3_train_AP_val_20261019_152515_UTC | 0.126619 | 0.305867 | 0.090613 | 0.022835 | True |
| 4 | train_v1_5labels | 0.039094 | 0.143145 | 0.031219 | 0.009978 | False |
| 5 | train_v3_all | 0.029551 | 0.181000 | 0.023063 | 0.007917 | True |
| 6 | train_v2_aug | 0.034378 | 0.068679 | 0.018912 | 0.004343 | True |
| 7 | train_test | 0.001174 | 0.076161 | 0.000136 | 0.000017 | False |

## Từng lớp

### train_v4_pilot_20261017_194418_192366_UTC_nbs4
| ID | Class | Bbox | P | R | AP50 | AP50-95 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | backwardMove | 22 | 0.386505 | 0.136364 | 0.152664 | 0.119261 |
| 1 | correctPosture | 44 | 0.506290 | 0.204545 | 0.238882 | 0.155974 |
| 2 | leftSideMove | 60 | 1.000000 | 0.079862 | 0.119130 | 0.050972 |
| 3 | passingNotes | 34 | 0.168855 | 0.264706 | 0.231692 | 0.163546 |
| 4 | rightSideMove | 61 | 0.646930 | 0.098361 | 0.109294 | 0.059434 |
### train_v4_pilot_20261017_194418_192366_UTC
| ID | Class | Bbox | P | R | AP50 | AP50-95 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | backwardMove | 22 | 1.000000 | 0.000000 | 0.042996 | 0.017926 |
| 1 | correctPosture | 44 | 0.544062 | 0.204545 | 0.186224 | 0.104050 |
| 2 | leftSideMove | 60 | 1.000000 | 0.000000 | 0.030685 | 0.011520 |
| 3 | passingNotes | 34 | 1.000000 | 0.000000 | 0.005373 | 0.001200 |
| 4 | rightSideMove | 61 | 1.000000 | 0.000000 | 0.035538 | 0.019041 |
### pilot_V3_train_AP_val_20261019_152515_UTC
| ID | Class | Bbox | P | R | AP50 | AP50-95 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | backwardMove | 22 | 0.056754 | 0.545455 | 0.047270 | 0.009630 |
| 1 | correctPosture | 44 | 0.082334 | 0.295455 | 0.077858 | 0.037736 |
| 2 | leftSideMove | 60 | 0.258822 | 0.200000 | 0.151764 | 0.023817 |
| 3 | passingNotes | 34 | 0.029609 | 0.029412 | 0.007903 | 0.001117 |
| 4 | rightSideMove | 61 | 0.205577 | 0.459016 | 0.168268 | 0.041874 |
### train_v1_5labels
| ID | Class | Bbox | P | R | AP50 | AP50-95 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | backwardMove | 22 | 0.053038 | 0.227273 | 0.044330 | 0.008750 |
| 1 | correctPosture | 44 | 0.031593 | 0.340909 | 0.043369 | 0.018266 |
| 2 | leftSideMove | 60 | 0.000000 | 0.000000 | 0.018454 | 0.004657 |
| 3 | passingNotes | 34 | 0.000000 | 0.000000 | 0.004783 | 0.001044 |
| 4 | rightSideMove | 61 | 0.110839 | 0.147541 | 0.045157 | 0.017175 |
### train_v3_all
| ID | Class | Bbox | P | R | AP50 | AP50-95 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | backwardMove | 22 | 0.012406 | 0.136364 | 0.014456 | 0.006405 |
| 1 | correctPosture | 44 | 0.034368 | 0.363636 | 0.034183 | 0.011281 |
| 2 | leftSideMove | 60 | 0.046059 | 0.116667 | 0.020363 | 0.005410 |
| 3 | passingNotes | 34 | 0.011116 | 0.058824 | 0.003966 | 0.000692 |
| 4 | rightSideMove | 61 | 0.043806 | 0.229508 | 0.042345 | 0.015796 |
### train_v2_aug
| ID | Class | Bbox | P | R | AP50 | AP50-95 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | backwardMove | 22 | 0.018471 | 0.136364 | 0.011276 | 0.002032 |
| 1 | correctPosture | 44 | 0.067982 | 0.090909 | 0.035311 | 0.008721 |
| 2 | leftSideMove | 60 | 0.071972 | 0.083333 | 0.031205 | 0.008187 |
| 3 | passingNotes | 34 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 4 | rightSideMove | 61 | 0.013463 | 0.032787 | 0.016770 | 0.002777 |
### train_test
| ID | Class | Bbox | P | R | AP50 | AP50-95 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | backwardMove | 22 | 0.000121 | 0.090909 | 0.000012 | 0.000002 |
| 1 | correctPosture | 44 | 0.001003 | 0.045455 | 0.000118 | 0.000015 |
| 2 | leftSideMove | 60 | 0.002530 | 0.116667 | 0.000325 | 0.000037 |
| 3 | passingNotes | 34 | 0.000080 | 0.029412 | 0.000003 | 0.000001 |
| 4 | rightSideMove | 61 | 0.002138 | 0.098361 | 0.000221 | 0.000033 |

## Lựa chọn và giới hạn

Chọn **pilot_V3_train_AP_val_20261019_152515_UTC** làm checkpoint tham chiếu cho lần fine-tuning được cho phép sau này. Bản sao giữ nguyên byte: `E:\Mo_Hinh_Train\CAMERA_AI_CLEAN\models\selected_5behaviors_20261022.pt`. SHA256 `3235b05ad368a4b9186a54327d079afb554fed700f96e46c6ecfc6fbb295c712`.

Model có điểm cao nhưng đã thấy ảnh validation trong train chỉ được xếp hạng chẩn đoán; không dùng điểm đó làm bằng chứng tổng quát hóa. Kiểm tra exact SHA và ứng viên tên gốc chỉ là mức sàng lọc, không chứng minh độc lập theo người/buổi/cảnh hay ảnh gần trùng. V3 đã gộp valid/test Smart Invigilator cũ, vì vậy không tái sử dụng những ảnh đó làm test cho lần fine-tuning.
Head V1 giữ riêng cho nhiệm vụ 3 nhãn; không đổi tên/lắp ID để so với 5 hành vi. Mọi bản sao model có trước kiểm toán được giữ nguyên, không đồng nghĩa là model được chọn.
Metadata pretrained=False hoặc đường dẫn nội bộ + code là bằng chứng nguồn gốc dự án hiện có; checkpoint không thể tự chứng minh tuyệt đối chuỗi nguồn gốc trọng số. Không tải model Internet, không train, không gộp dataset.
Các lỗi (nếu có) được ghi trong METRICS_*.json; không điền số 0 thay cho mô hình đánh giá thất bại.

## Kiểm tra nguồn gốc và dữ liệu gốc hiện tại

V1/train_test trỏ data.yaml gốc. Bộ phân giải Ultralytics có fallback ../train/images → train/images trong project. Tuy nhiên train hiện có 7514 ảnh, khác 551 ảnh Smart Invigilator lịch sử; valid hiện có 1117 ảnh và test 200 ảnh. Không thể coi tập hiện tại là bằng chứng chính xác của tập đã train khi tạo checkpoint. 108 ảnh exact trùng AI-Proctor trên đường dẫn train hiện tại chỉ là ứng viên phơi nhiễm theo đường dẫn, không kết luận V1/test đã học các ảnh đó. Giữ hai model này trong bảng số đo nhưng chưa chọn làm baseline do provenance chưa khóa. Xem ROOT_DATASET_CURRENT_STATE.json.

V3 metadata pretrained=True là mặc định khi tải V2 nội bộ: train_args.model trỏ runs/train_v2_aug/weights/best.pt, khớp train_v3.py. V2 khởi tạo yolo11n.yaml với pretrained=False. Không diễn giải riêng cờ này là tải trọng số Internet. Pilot chính resume last.pt của chính lượt scratch, khớp hồ sơ phục hồi.

Precision=1 khi recall=0 ở V4 pilot cũ là kết quả nội suy/ngưỡng F1 của Ultralytics, không có nghĩa nhận diện tốt. Đọc P/R cùng AP và số bbox.
