# Lọc tiếp V3 và train thử theo nguồn

Ngày 19/10/2026, giờ Việt Nam. Tên các thư mục run dùng UTC.

## Kết quả bổ sung

Đã xem thêm **44 ứng viên V3** ưu tiên nhãn nguồn backwardMove và passingNotes. Giữ **4 mẫu ảnh / 17 box**, giữ ngoài 40 ứng viên sau kiểm nhãn và overlay.

- VR001: một ảnh góc rộng, gán đủ 10 người nhìn rõ; một backwardMove và chín correctPosture. Không giữ ID passingNotes nguồn khi không thấy trao giấy.
- VR014: ROI hai người làm bài rõ; hai box correctPosture.
- VR029: ROI nửa phải của phòng, hai người làm bài và hai người nhìn sang phía nhau; hai correctPosture, một leftSideMove, một rightSideMove. Vùng trái có người cầm giấy chưa rõ không được đưa vào mẫu này.
- VR043: ROI người áo caro xanh ngoái ra sau; một backwardMove. Mảnh thân/cằm ở biên không có hành vi đánh giá được không phải ví dụ nhãn.

**Ba ROI là vùng cắt từ ba ảnh nguồn khác nhau, không phải nhân nhiều bản từ cùng một ảnh để tăng số lượng.** Chỉ vùng đã xuất được duyệt; không coi toàn bộ ảnh nguồn tương ứng là đã sạch. Mỗi mẫu giữ đường dẫn ảnh/nhãn nguồn, SHA-256, tọa độ crop và box ở hệ tọa độ nguồn lẫn ảnh xuất.

Không nhận thêm passingNotes trong lô này: ảnh chỉ tay vào bài/giấu tay chưa đủ bằng chứng; ảnh trao giấy rõ còn lại gần các mẫu đã có. Ảnh VR021 bị giữ ngoài ở vòng QA do hướng đầu bị khăn che, chưa đủ chắc chắn ngoái sau.

## Tổng số hiện tại

**203 mẫu ảnh sạch / 353 box** (tăng từ 199 / 336), gồm kho train kết hợp **197 ảnh / 341 box** và **6 ảnh / 12 box** chẩn đoán.

| Nhãn | Box trong kho train kết hợp |
|---|---:|
| backwardMove | 42 |
| correctPosture | 97 |
| leftSideMove | 76 |
| passingNotes | 44 |
| rightSideMove | 82 |

V3 đã có 70 mẫu nguồn được chọn: 30 đã duyệt trước, 36 từ lô ghép trước và 4 trong lô này. Còn **742/812 ảnh V3 chưa được chấp nhận**; gồm cả ảnh giữ ngoài và ảnh chưa xem, không mặc định đều dùng được. Tiến độ hàng đợi nằm trong `TIEN_DO_782_SAU_GHEP.json` ở thư mục kiểm duyệt.

## Kiểm tra dữ liệu

- Ultralytics tải thành công toàn bộ 203 ảnh / 353 box và biến đổi về tensor 3×416×416: không ảnh hỏng, không ảnh nền do thiếu nhãn, đúng ID 0–4 và box hợp lệ.
- 812 lượt kiểm SHA-256 nguồn/bản xuất sau khi tải đều khớp; không sửa/xóa/di chuyển nguồn hoặc các phiên bản sạch trước.
- Không có trùng hash hoặc ứng viên dHash gốc/lật Hamming ≤8 giữa các split trong từng cấu hình; bốn mẫu mới không tạo cặp gần hash ≤8 với kho đã chọn. Điều này không biến các ảnh cùng cảnh thành mẫu độc lập; toàn bộ nhóm V3 vẫn ở cùng split theo từng thí nghiệm.
- Nâng script đóng gói để nhận bản trước theo tham số, hỗ trợ lô tăng dần và ảnh ROI; không còn cố định vào bản 163 ảnh đầu tiên.

## Chia tập và train thử

| Cấu hình | Train | Validation | Test/chẩn đoán |
|---|---:|---:|---:|
| V3_train_AP_val (mặc định) | **75 ảnh / 120 box** | **122 ảnh / 221 box** | 6 ảnh / 12 box |
| AP_train_V3_val | 127 ảnh / 232 box | 70 ảnh / 109 box | 6 ảnh / 12 box |
| Kho kết hợp, validation chẩn đoán | 197 ảnh / 341 box | 6 ảnh / 12 box | không có final test riêng |

Đã hoàn tất pilot **V3_train_AP_val**, dừng sớm ở epoch 82 và chọn best.pt tại epoch 52: YOLO11n khởi tạo ngẫu nhiên, pretrained=False, CPU, imgsz=416, batch=4, tối đa 120 epoch, patience=30, không lật ngang/dọc và không mosaic. Toàn bộ AI-Proctor đã duyệt dành cho validation đủ 5 lớp; không trộn V3 cùng phòng vào cả train và validation.

Epoch đầu hoàn thành nhưng callback ghi tiến độ đọc sai thuộc tính best_epoch đã làm tiến trình dừng. Đã sửa sang thuộc tính stopper.best_epoch của bản Ultralytics cài tại máy, kiểm hash các đầu vào không đổi và tiếp tục từ checkpoint last.pt cùng run. Checkpoint tiếp tục này là trọng số của chính lượt train khởi tạo ngẫu nhiên, không phải pretrained bên ngoài.

Kết quả và trạng thái thật được ghi trong `TRANG_THAI_TRAIN.json`, `NHAT_KY_TRAIN.log`, và `KET_QUA_TRAIN_PILOT.json`. Không coi validation dùng chọn best.pt là final test độc lập. Sáu ảnh CCTV chẩn đoán chỉ có hai lớp và đã dùng trong pilot cũ.

Kho kết hợp 197 ảnh chưa có validation độc lập đủ 5 lớp. Pilot tách nguồn dùng 75 ảnh train để đo khả năng học sang nguồn khác; số này không phải tổng kho train. Chưa triển khai model vào webcam.

Con trỏ bản mới: `E:/Mo_Hinh_Train/bo_du_lieu_sach_5_nhan/KET_HOP_V3_MOI_NHAT.json`. Bản baseline 163 ảnh trong DANG_SU_DUNG.json vẫn được giữ nguyên.

## Kết quả cuối của pilot

Validation mAP@0.5=0,0906; mAP@0.5:0.95=0,0228. Tại confidence 0,25: 26 TP, 214 FP, 195 FN trên AI-Proctor; passingNotes 0 TP / 34 GT box. Model chưa đủ tốt để triển khai. Báo cáo đầy đủ: [BAO_CAO_TRAIN_PILOT.md](BAO_CAO_TRAIN_PILOT.md).
