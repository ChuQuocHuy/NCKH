# Báo cáo hoàn thiện code kiểm duyệt dữ liệu Camera AI CLEAN

Ngày hoàn thiện: 2026-10-23T19:54:41+07:00 (Asia/Saigon). Thư mục dự án: E:/Mo_Hinh_Train/CAMERA_AI_CLEAN.

## 1. Kết quả và giới hạn hiện tại

- Đã có workflow thống nhất cho dữ liệu ảnh tĩnh 5 nhãn: tạo phiên kiểm duyệt → xem bảng ảnh/bbox → sửa tọa độ và lớp → giữ/bỏ từng nhãn hoặc loại ảnh → xác nhận đủ người → lưu revision → xuất manifest đã duyệt → lập kế hoạch chuẩn bị. Nhãn nguồn không bị ghi đè.
- Mọi nhãn từ YOLO/proposals bắt đầu pending. Lưu nháp không phải phê duyệt. Người duyệt phải tự kiểm tra toàn ảnh; code kiểm tra xác nhận, số người và các bbox, không tự chứng minh đã thấy mọi người.
- Catalog bảo vệ lịch sử nằm trong CLEAN, khớp đúng 1.406 hash cũ, giữ 1.439 bản ghi và provenance. Workflow không còn phải đọc valid/test ở gốc; thực nghiệm chạy khi quyền đọc các thư mục đó bị chặn.
- 106/106 unittest đạt, gồm nguyên 66 bài cũ và 40 bài mới; 0 thất bại/lỗi/bỏ qua trong lượt xác minh cuối. Có 18 smoke/check CLI vận hành đạt và một probe môi trường cô lập; probe đã chạy nhưng tái lập offline chưa đạt vì thiếu wheelhouse.
- Không train thật, không mở webcam, không cài gói, không sửa checkpoint, không mở khóa materialize/train. Không di chuyển/xóa/ghi đè 69 file Python cũ hoặc dữ liệu nguồn. Mọi code, backup, catalog, fixture, venv thử riêng, log và báo cáo mới nằm trên E.

## 2. Những file mới hoặc đã sửa

| File trong CLEAN | Vai trò |
|---|---|
| `core/review.py` (mới) | Kiểm duyệt ảnh/bbox, revision, hash nguồn, export manifest, near-duplicate và contact sheet |
| `core/review_gui.py` (mới) | Editor ảnh tĩnh OpenCV, chọn/vẽ lại bbox, đổi class, keep/drop, lưu nháp/phê duyệt; import không mở cửa sổ |
| `core/provenance.py` (mới) | Đọc catalog nội bộ có pin SHA256; kiểm tra hash và nguồn protected |
| `core/environment.py` (mới) | So phiên bản/dependency theo profile và probe venv mới bằng pip dry-run offline |
| `scripts/review_dataset.py` (mới) | CLI create/check/gui/decide/sheet/near/export |
| `scripts/check_environment.py` (mới) | CLI --profile data/gui/full và --recreate-check |
| `tests/test_review_workflow.py` (mới) | 40 test mới gồm sửa bbox, pending/approval, chain, tamper, near, source protection và môi trường |
| `config/history_catalog.json` (mới) | Trỏ catalog tương đối trong CLEAN và pin SHA256/count |
| `config/environment.lock.json` (mới) | Snapshot 41 distribution, Python/platform và build torch/torchvision CPU |
| `config/review_manifest.example.json` (mới) | Mẫu intake với source/session/group/scene/split/role |
| `datasets/reference/history_catalog_v1.json` (mới) | Catalog hash/provenance/dHash lịch sử, không chứa bản sao ảnh |
| `datasets/reference/history_catalog_v1.migration.json` (mới) | Bằng chứng old/new set bằng nhau, không đọc lại gốc khi vận hành |
| `requirements-data.txt` (mới) | Pillow, PyYAML, packaging cho data/headless |
| `requirements-review-gui.txt` (mới) | Bổ sung NumPy/OpenCV cho editor desktop; tùy chọn với data-only |
| `requirements.txt` (mới) | Profile đầy đủ AI CPU |
| `requirements-lock-win-py313.txt` (mới) | Pin các phiên bản hiện cài trên Windows x64/Python 3.13.15 |
| `requirements-optional.txt` (mới) | Ghi rõ các tính năng optional, không tự cài gói |
| `core/dataset.py` (sửa) | Catalog nội bộ thay quét gốc; đọc ảnh an toàn dùng chung; xác minh review ledger, source/session/scene gate; nhãn tự động không thể approved chỉ bằng bool |
| `config/project.json` (sửa) | Roots cũ chỉ giữ làm metadata; cổng training_enabled và dataset_materialization_enabled vẫn False |
| `README.md` (sửa) | Hướng dẫn từng bước, phím editor, schema, môi trường và giới hạn |

Chỉ ba file đã có trong CLEAN được thay đổi: core/dataset.py, config/project.json và README.md. Các file test cũ, core/runtime.py, models.py, checkpoint loader và scripts/train.py không bị sửa. Đã sao lưu 45 file trước sửa tại `E:\Mo_Hinh_Train\CAMERA_AI_CLEAN\archive\before_review_workflow_completion_20261023_122031_UTC`; before.json trong thư mục làm việc ghi hash từng bản.

## 3. Chức năng cũ đã được thay thế và phần còn giữ

| Nguồn cũ | Phần tái sử dụng/chuyển | Mức thay thế |
|---|---|
| gan_lai_nhan_5_lop.py | Quy tắc bbox pixel, một người/một bbox, xác nhận toàn ảnh và nguồn/hash; Editor.rectangle/set_class/action + save_decision | Sửa/duyệt cho intake mới đã có; schema hàng đợi cũ không tự import |
| duyet_69_bbox.py | Keep/drop từng bbox, quyết định gắn nguồn và reviewer | Ledger JSON có revision thay ghi đè CSV; không tiếp tục lô cũ tự động |
| xem_nhan_hop_le.py | Lấy mẫu theo source/class, overlay có màu và nhãn | Thay phần xem dữ liệu 5 lớp; adapter ontology nguồn và lập chỉ mục riêng cũ chưa chuyển hết |
| kiem_tra_gan_trung.py | Tái dùng trực tiếp descriptor/BK-tree đã có trong core/dataset; tìm trong cùng phiên, so lịch sử và mirror | Có candidate/truncation; chưa thay MAE/thumbnail và mọi bảng nghiên cứu cũ |
| kiem_tra_theo_quy_chuan.py | Kiểm soát hash/role, provenance source/session/scene/group và kiểm duyệt ngữ nghĩa do người xác nhận | Chưa có importer mọi CSV/ledger và mapping ontology cũ |
| tao_bang_20_mau.py | Bảng ảnh có bbox, chọn mẫu phân tầng, limit 20 | Đã có CLI sheet; không hard-code lô/timestamp/ID |

Không sao chép nguyên script cũ, không import/runpy/exec bất kỳ script cũ nào. Dùng chung runtime.sha256/write_json/new_run và dataset.parse_label/local_image_open/descriptor/_BKTree; không tạo parser/bộ hash trùng cho từng lô.

## 4. Hợp đồng kiểm duyệt và bảo toàn dữ liệu

- Intake là danh sách JSON theo config/review_manifest.example.json. Có thể thiếu nhãn để vẽ mới; nếu có nhãn YOLO thì vẫn pending. Có thể nhập proposals.jsonl của ảnh tĩnh; proposal video nhiều frame bị từ chối rõ ràng.
- Phiên lưu frozen image hash, nhãn nguồn/hash, nguồn, buổi quay, nhóm cảnh, vai trò và split. Mỗi sửa nhãn tạo annotation riêng dưới runs/review_*/annotations và một JSON revision mới; không ghi vào nguồn.
- Mỗi object phải có ID riêng, class nguyên 0..4, bbox hữu hạn/nằm trong ảnh và action pending/keep/drop. Drop cần lý do; bbox giữ trùng nhau bị từ chối. Editor hỗ trợ chọn bbox, vẽ lại tọa độ, thêm bbox, đổi class và keep/drop.
- Approve đòi reviewer, all_people_checked=True, số người hợp lệ khớp số bbox giữ và mọi proposal đã keep/drop. Ảnh nền không người đòi background=True cùng ghi chú. Metadata bắt buộc source_id, dataset_id, session_id, group_id, split, original_role không được thiếu/unknown.
- Rejected image cần lý do và được giữ trong ledger, không xuất vào manifest. Phải xử lý mọi ảnh approved/rejected mới export; không có thao tác tự động accept-all trong production.
- Manifest export pin SHA decision và annotation đã sửa; source/hash/provenance phải khớp phiên. Draft mới, sửa nhãn, thay nguồn, đổi group hoặc hash nguồn làm manifest cũ bị từ chối.
- prepare_dataset nhận reviewed annotation khác thư mục nguồn chỉ khi ledger xác minh thành công. Manifest cũ declared approved=true có thể lập plan để đối chiếu, nhưng không được coi là verified ledger; future training_data_gate đòi ledger. Nhãn tự động có cờ approved=true mà thiếu ledger bị từ chối.
- Catalog chặn ảnh protected dù copy/đổi tên. Path/role/source hash và session/scene/group cũng được kiểm tra. Không tự đổi split hay gộp dataset_id. Các flags training_accepted/materialized không bị bật bởi review.
- Overlay không mirror hình người; trái/phải theo người được quan sát. Nhãn thumbnail dùng class ID kèm legend để không đè chữ. Đã xem trực tiếp bảng ảnh giả sau sửa; không có bố cục chữ chồng như bản đầu.
- Hash/revision là kiểm soát tính toàn vẹn cục bộ, không phải chữ ký điện tử/xác thực reviewer hay bằng chứng thuật toán rằng mọi người đều đã được kiểm tra.

## 5. Chuyển catalog bảo vệ lịch sử

- Cơ chế trước: manifest AP tham chiếu cùng ảnh trong ROOT/valid/images và ROOT/test/images. Đã tính tập hash cũ trước khi đổi code, rồi kiểm tra set equality: old=1406, new=1406; old_only=[], new_only=[].
- Catalog: `E:\Mo_Hinh_Train\CAMERA_AI_CLEAN\datasets\reference\history_catalog_v1.json`; SHA256 `f4edf638a7fbb4dc5472d106463cde488d092815e72b356fd55e96100ade5220`. Có 1439 bản ghi, gồm 122 mẫu tham chiếu AP và các bản ghi valid/test gốc; trùng hash vẫn giữ từng nguồn/role, không xóa bản ghi lịch sử.
- Giữ nguyên source_metadata và original_source_image/reference_id của manifest AP. Những trường phiên quay/nhóm cảnh không có bằng chứng để suy ra được giữ null: cả 1.439 bản ghi chưa có session_id đã xác minh. Không dùng tên file để tạo lịch sử giả.
- core/dataset.reserved_validation_hashes nay đọc core/provenance từ JSON nội bộ, không rglob ảnh gốc. Runtime kiểm pin SHA, mapping/count/schema và tập hash của records; catalog lỗi hoặc thiếu thì fail closed.
- Unit test so set đã di trú, test không được phép rglob nguồn cũ, catalog sai hash, và copy một ảnh protected đổi tên vẫn không được vào train đều đạt. Test và smoke chạy khi đọc ROOT/valid và ROOT/test bị chặn hoàn toàn.
- Danh mục là snapshot, không khẳng định phủ toàn bộ train exposure của mọi checkpoint. Nguồn lịch sử thay đổi/thêm mẫu bảo vệ phải tạo catalog phiên bản mới và kiểm tra lại. Hash không bảo đảm nhận ra mọi crop/re-encode; dHash/mirror cho ứng viên cần người xem, không tự chứng minh độc lập theo người/cảnh.

## 6. Môi trường bắt buộc, tùy chọn và tái tạo

- Nền đã kiểm tra: Windows AMD64, Python 3.13.15; torch runtime 2.14.1+cpu, torchvision runtime 0.29.1+cpu; metadata tương ứng 2.14.1/0.29.1. check_environment(full) kiểm thêm CPU build, không chỉ metadata tên phiên bản.
- Data/headless: Pillow 12.3.0, PyYAML 6.0.3, packaging 26.3. GUI tùy chọn cho data-only: numpy 2.5.4 và opencv-python 5.0.0.93. Full AI thêm ultralytics 8.4.175, torch/torchvision cùng dependency closure. Profile data không đòi torch/CV2.
- Snapshot lock ghi 41 distribution hiện có và phiên bản chính xác; pip check đạt, 0 broken requirements. Không cài/update/uninstall gói, không chỉnh .venv đang dùng.
- Probe thực tế đã tạo venv mới `runs/environment_check_20261023_124038_789586_UTC/isolated_env`; không bật system-site-packages, kiểm tra find_spec(PIL) xác nhận không mượn Pillow từ .venv cũ.
- Chỉ chạy pip install với --dry-run --ignore-installed --no-index --only-binary=:all: --no-cache-dir. Không có package nào được cài. Resolver exit 1 vì wheelhouse trống/thiếu anyio==4.15.1; vì thế tái tạo offline chưa được chứng nhận.
- Cần chuẩn bị wheelhouse đúng Windows/Python/CPU và hash artifact trong một nhiệm vụ được phép sau này, rồi cài/kiểm thử trên môi trường mới. File lock hiện là pin phiên bản, chưa phải lock kèm wheel/SHA dùng để tái lập bit-for-bit. Không suy từ metadata pass rằng có thể cài lại offline ngay.

## 7. Kết quả kiểm thử

| Nhóm | Kết quả cuối |
|---|---|
| Unit test cũ | 66/66 đạt, file test cũ không sửa |
| Unit test mới | 40/40 đạt |
| Tổng unittest | 106/106, 0 failures/errors/skips |
| Smoke/CLI vận hành ngoài unittest | 18/18 đạt |
| Probe tái tạo môi trường offline | Đã chạy trên venv riêng; chưa đạt resolve wheel, exit 1 do thiếu gói cục bộ |
| Kiểm tra sau sửa hình hiển thị | 106/106 lại đạt; sheet, chain và prepare plan đạt |

Lượt đầu 104 tests có một failure do overlay tự phóng to ảnh nhỏ. Đã sửa không upscale và thêm test chống đổi source hash/profile data; lượt 106 tests đạt. Sau khi quan sát bảng ảnh thấy chữ dài chồng nhau, đã đổi tag bbox ngắn và thêm legend; lượt xác minh cuối 106 tests tiếp tục đạt. Log đầu không bị xóa.

Các test mới kiểm tra: pending của nhãn nhập/proposal; bbox sai class/biên/NaN/trùng; giữ/bỏ/sửa; số người và background; thiếu provenance; revision không ghi đè; manifest hết hiệu lực sau draft; đổi hash/nguồn/nhãn/group; near trong cùng split/mirror và giới hạn; rendering headless; vòng điều khiển GUI với window/input được mock; catalog và môi trường. GUI cửa sổ thật chưa được người dùng nghiệm thu; không chạy webcam.

Smoke tạo 3 ảnh tổng hợp có 5 bbox mỗi ảnh, không người thật: pending → từ chối export chưa duyệt → lưu quyết định synthetic rõ ràng → export → prepare plan; source hashes giữ nguyên. Chạy thêm validate, train plan, cổng --execute từ chối, kiểm tra environment/pip/realtime --check. Dataset giả không được coi là dữ liệu nghiên cứu đã duyệt.

| Check | Exit thực tế / mong đợi |
|---|---|
| review_create | 0 / 0 |
| review_check_pending | 0 / 0 |
| review_sheet | 0 / 0 |
| review_near | 0 / 0 |
| review_export_pending_denied | 2 / 2 |
| review_decide_R000001 | 0 / 0 |
| review_decide_R000002 | 0 / 0 |
| review_decide_R000003 | 0 / 0 |
| review_export_approved | 0 / 0 |
| prepare_reviewed_plan | 0 / 0 |
| validate_synthetic | 0 / 0 |
| train_outline_locked | 0 / 0 |
| train_execute_denied | 2 / 2 |
| materialize_denied | 2 / 2 |
| environment_full | 0 / 0 |
| environment_data | 0 / 0 |
| pip_check | 0 / 0 |
| realtime_check_no_camera | 0 / 0 |

Toàn bộ log/argv và artifacts: `E:\Mo_Hinh_Train\CAMERA_AI_CLEAN\reports\completion_checks_completion_20261023_122031_UTC`. Lệnh chuẩn: `E:/Mo_Hinh_Train/.venv/Scripts/python.exe -B -m unittest discover -s tests -t . -v` từ CLEAN. Log cuối: unittest_verified.log; kết quả CLI: checks_final.json; lần xác minh rendering: verification_after_render_fix.json.

### Bằng chứng độc lập và toàn vẹn

- Parse/import graph 21 file ứng dụng: không import 69 module cũ, không có exec/eval/runpy/importlib dynamic execution trong code ứng dụng.
- Sitecustomize guard của subprocess chặn file/module legacy, ROOT/valid và ROOT/test, train thật, camera/network, và mọi ghi/rename/delete vào đầu vào bảo vệ; chỉ fixture/output mới được ghi. Không có lần thử đọc/import legacy hoặc nguồn lịch sử, không có gọi train/camera thật. Các phép dò mạng của thư viện bị chặn, không tải tài nguyên.
- Trong log tài nguyên E ngoài CLEAN và ngoài .venv, chỉ thấy phép dò OS E:/etc/os-release; không có dữ liệu valid/test gốc. Các đường dẫn nguồn nằm trong catalog là metadata, không phải lệnh đọc file.
- 539 SHA256 bảo vệ không đổi; metadata của 52255 file nguồn không đổi; 41 METADATA distribution của .venv không đổi. 69/69 Python gốc vẫn bằng archive. Không tuyên bố hash lại toàn bộ byte của tất cả ảnh nguồn; phần còn lại được so size/mtime cộng guard chống ghi.
- Checkpoint selected_5behaviors_20261022.pt còn SHA256 `3235b05ad368a4b9186a54327d079afb554fed700f96e46c6ecfc6fbb295c712`; loader, mapping 0 backwardMove / 1 correctPosture / 2 leftSideMove / 3 passingNotes / 4 rightSideMove và CPU vẫn đúng. Các smoke/test không đo chất lượng model trên dữ liệu thật.

## 8. Phụ thuộc ngoài CLEAN còn tồn tại

| Phụ thuộc | Có cần cho workflow dữ liệu mới? |
|---|---|
| E:/Mo_Hinh_Train/.venv và Python nền C:/Users/chuqu/AppData/Local/Programs/Python/Python313 | Có interpreter/package; đã pin/check nhưng chưa có wheelhouse để recreate offline |
| Ảnh/nhãn intake trên E do người dùng chỉ định | Là đầu vào có chủ đích, chỉ đọc; không phải phụ thuộc script cũ |
| Desktop session/OpenCV GUI | Chỉ khi mở editor gui; data-only/headless không cần |
| Arial tại C:/Windows/Fonts/arial.ttf | Còn dùng theo backend AI/plotting hiện có; renderer review dùng font Pillow cục bộ |
| Root/valid và Root/test lịch sử | Không còn cần khi workflow/cổng data chạy; metadata gốc giữ trong catalog |
| 69 file Python gốc | Không cần cho workflow mới; audit_project default vẫn đọc như dữ liệu kiểm toán lịch sử |
| .work script lịch sử và các bộ nguồn/ledger riêng cũ | Chỉ tái lập/quy trình nghiên cứu cũ; không phải entrypoint kiểm duyệt mới |

## 9. Chức năng còn thiếu và phạm vi sẵn sàng

- Sẵn sàng tiếp nhận ảnh tĩnh 5 lớp trên E, nhập nhãn/proposal chưa duyệt, sửa/duyệt có ledger, phát hiện gần trùng và xuất manifest để lập kế hoạch. Trước dữ liệu thật cần khai đúng provenance/session/group và người duyệt kiểm tra từng ảnh.
- Chưa materialize/copy ảnh và nhãn thành một dataset YOLO mới. Chưa có data.yaml mới được phê duyệt cho train; chưa chạy fine-tune CPU thật. Đây là giới hạn chủ đích theo yêu cầu, không mở khóa các cổng để làm demo.
- Chưa có importer tự động từ video proposals: cần trích frame và giữ timestamp/session; chưa tự chuyển các schema CSV/JSON/ontology 6/11 lớp hay hàng đợi của chiến dịch cũ sang schema mới.
- Chưa thay toàn bộ báo cáo MAE/thumbnail/lineage đa nguồn và nghiệp vụ ledger lịch sử của kiem_tra_theo_quy_chuan. Near-duplicate hiện là dHash/mirror/candidate review, không tự quyết định bỏ/gộp hoặc xác nhận độc lập; còn cần người kiểm tra.
- Không có chức năng máy tự xác nhận đủ người/ý nghĩa hành vi. Số người/checklist là xác nhận có trách nhiệm của reviewer, không phải nhãn tự phát hiện được tin cậy.
- Môi trường mới offline chưa cài thử được vì thiếu wheelhouse; chưa kiểm thử GUI trên desktop thật hoặc phiên chạy lâu. Không có cam kết chất lượng nhận diện, FPS thực tế hay hội tụ sau fine-tune.

## 10. File cũ đủ điều kiện xem xét cách ly

Không có file cũ nào bị di chuyển/xóa/ghi đè. Bảng dưới chỉ là đánh giá kỹ thuật, không phải lệnh dọn. Trước cách ly vẫn cần kiểm tra caller/shortcut/task ngoài cây nguồn, đóng workflow cũ, giữ bản archive cùng SHA và khả năng restore.

| File gốc | Đánh giá mới | Điều kiện còn lại |
|---|---|---|
| `duyet_69_bbox.py` | DU_DIEU_KIEN_KY_THUAT_CHO_WORKFLOW_MOI | Xác nhận không còn dùng GUI/CSV của chiến dịch 69 bbox; giữ archive và kiểm tra caller ngoài cây nguồn |
| `tao_bang_20_mau.py` | DU_DIEU_KIEN_KY_THUAT_CHO_WORKFLOW_MOI | Xác nhận không còn cần schema/hồ sơ theo lô cũ; giữ archive |
| `xem_nhan_hop_le.py` | CO_DIEU_KIEN_PHAM_VI_5_NHAN | Chỉ cách ly nếu không còn cần lập chỉ mục/mapping ontology nguồn cũ |
| `kiem_tra_gan_trung.py` | CO_DIEU_KIEN_PHAM_VI_DHASH | Chưa thay báo cáo MAE/thumbnail và tái lập chiến dịch nhiều nguồn cũ |
| `gan_lai_nhan_5_lop.py` | GIU_BAN_GOC_DO_CALLER_CU | lam_sach_lo_01.py:286 đọc hash editor; lam_sach_lo_02.py:50 còn copy, builder cũ chưa chuyển |
| `kiem_tra_theo_quy_chuan.py` | GIU_CHO_LEGACY_PROVENANCE | Chưa có adapter đầy đủ CSV/ledger/ontology lịch sử; không tuyên bố thay toàn bộ |

- Có thể đưa duyet_69_bbox.py và tao_bang_20_mau.py vào danh sách cách ly kỹ thuật cho workflow mới sau xác minh caller/lô cũ. Xem_nhan_hop_le.py và kiem_tra_gan_trung.py chỉ là ứng viên có điều kiện theo phạm vi đã thay.
- Gan_lai_nhan_5_lop.py đã được thay chức năng editor cho dataset mới nhưng chưa được loại bản gốc: lam_sach_lo_01 đọc SHA của nó, lam_sach_lo_02 còn copy nó. Lam_sach_lo_01, bo_sung_du_lieu_da_xem và lam_sach_lo_02 vẫn phải giữ cho đến khi đóng/chuyển closure cũ.
- Kiem_tra_theo_quy_chuan.py chưa đủ cơ sở cách ly toàn bộ do adapter/hồ sơ lịch sử chưa chuyển hết. 46 ứng viên có điều kiện từ báo cáo kiểm toán trước vẫn giữ các điều kiện cũ; không nâng thành quyền xóa tự động.
- Chi tiết SHA/path/bản sao của các file vừa đánh giá: quarantine_assessment.json trong thư mục bằng chứng. Muốn cách ly ở lượt sau phải dùng quarantine mới có manifest original_path/destination/hash và restore khi đích vắng mặt; không overwrite bản gốc đã đổi.

## 11. Cách sử dụng ngay cho dataset mới

```powershell
Set-Location 'E:\Mo_Hinh_Train\CAMERA_AI_CLEAN'
$py = 'E:\Mo_Hinh_Train\.venv\Scripts\python.exe'
& $py -B -m scripts.check_environment --profile full
& $py -B -m scripts.review_dataset create --manifest E:/DATASET_MOI/intake.json
# Thay SESSION bằng đường dẫn runs/review_* vừa được in ra.
& $py -B -m scripts.review_dataset near --session SESSION
& $py -B -m scripts.review_dataset sheet --session SESSION --limit 20
& $py -B -m scripts.review_dataset gui --session SESSION --reviewer TEN_NGUOI_DUYET
& $py -B -m scripts.review_dataset export --session SESSION
# Chỉ lập kế hoạch, không thêm --execute.
& $py -B -m scripts.prepare_dataset --manifest MANIFEST_DA_DUYET
```

Phím editor và mẫu decision JSON được giải thích trong README. Có thể dùng CLI decide cho môi trường headless. Không dùng lại script train cũ hoặc mở cổng train/materialize chỉ để kiểm tra dữ liệu.

## 12. Các artifacts kiểm chứng

- Backup trước sửa: `E:\Mo_Hinh_Train\CAMERA_AI_CLEAN\archive\before_review_workflow_completion_20261023_122031_UTC`.
- Catalog/migration proof: `E:\Mo_Hinh_Train\CAMERA_AI_CLEAN\datasets\reference\history_catalog_v1.migration.json`.
- Fixture giả: `E:\Mo_Hinh_Train\CAMERA_AI_CLEAN\temp\review_workflow_persistent_smoke_20261023_122031`.
- Phiên kiểm duyệt giả: `E:\Mo_Hinh_Train\CAMERA_AI_CLEAN\runs\review_20261023_124020_227285_UTC`.
- Manifest giả sau duyệt: `E:\Mo_Hinh_Train\CAMERA_AI_CLEAN\runs\review_20261023_124020_227285_UTC\exports\manifest_e69f48c2e8cb4cf5988ccf73e813a8e3.json`.
- Bảng ảnh đã xem sau sửa: `E:\Mo_Hinh_Train\CAMERA_AI_CLEAN\runs\review_20261023_124020_227285_UTC\previews\sheet_a7bed4d80425416d8e2de6cf08bdf3ed.png`.
- Log/test/integrity: `E:\Mo_Hinh_Train\CAMERA_AI_CLEAN\reports\completion_checks_completion_20261023_122031_UTC`. Các JSON giữ nguyên lệnh/exit code và kết quả chưa tái tạo offline được.

Các artifacts có chữ synthetic chỉ dùng kiểm thử, không được tính là phê duyệt dữ liệu nghiên cứu thật. Toàn bộ cổng train/materialize trên đĩa vẫn False; checkpoint, nguồn và 69 file cũ được giữ nguyên.
