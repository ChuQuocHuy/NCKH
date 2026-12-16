@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>nul
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=E:\Mo_Hinh_Train\.venv\Scripts\python.exe"
set "ENTRY=%ROOT%03_user\main.py"
if /I "%~1"=="--help" goto :show_help
if /I "%~1"=="-h" goto :show_help
if /I "%~1"=="/?" goto :show_help
if not exist "%PY%" goto :missing_python
if not exist "%ENTRY%" goto :missing_entry
if "%~1"=="" goto :default_check
if /I "%~1"=="--check" goto :check
if /I "%~1"=="--video" goto :video
if /I "%~1"=="--camera" goto :camera
echo [LOI] Tham so khong hop le: "%~1"
echo Dung --help de xem huong dan.
exit /b 2

:default_check
echo CAMERA AI - HO TRO GIAM THI PHONG THI ^(5 HANH VI, CPU-ONLY^)
echo Khong co tham so: chi kiem tra model/config, khong mo webcam.
goto :check

:check
"%PY%" -B "%ENTRY%" check
exit /b %ERRORLEVEL%

:video
if "%~2"=="" goto :missing_video
set "VID_ARG=%~2"
if "%VID_ARG:~0,1%"=="-" goto :missing_video
echo [CAMERA AI] NGUON: VIDEO DEMO DU PHONG - KHONG PHAI WEBCAM
call :collect_extra %*
"%PY%" -B "%ENTRY%" demo --video "%~2"%EXTRA_ARGS%
exit /b %ERRORLEVEL%

:camera
if "%~2"=="" goto :missing_camera
set "CAM_IDX=%~2"
if "%CAM_IDX:~0,1%"=="-" goto :invalid_camera
echo [CAMERA AI] WEBCAM TRUC TIEP - camera %CAM_IDX%
echo AI chi dua dau hieu ho tro giam thi - khong ket luan gian lan.
call :collect_extra %*
"%PY%" -B "%ENTRY%" camera --camera "%CAM_IDX%"%EXTRA_ARGS%
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :camera_failed
exit /b %RC%

:camera_failed
echo [CANH BAO] Phien camera loi, ma %RC%. Xem session.json.
echo Kiem tra quyen Camera Windows, chi so camera, hoac dung --video.
exit /b %RC%

:missing_python
echo [LOI] Khong tim thay Python ao tren o E:.
exit /b 2

:missing_entry
echo [LOI] Khong tim thay cong chay nguoi dung: "%ENTRY%"
exit /b 2

:missing_video
echo [LOI] Thieu duong dan video hop le sau --video.
echo Vi du: MO_DEMO_CAMERA_AI.cmd --video "E:\duong_dan\demo_backup_5behaviors.avi"
exit /b 2

:missing_camera
echo [LOI] Thieu chi so camera sau --camera ^(vi du: --camera 0^).
echo Dung --help de xem huong dan.
exit /b 2

:invalid_camera
echo [LOI] Chi so camera khong hop le sau --camera: "%CAM_IDX%" ^(phai la so nguyen tu 0 tro len, vi du: --camera 0^).
echo Dung --help de xem huong dan.
exit /b 2

:collect_extra
set "EXTRA_ARGS="
shift
shift
:collect_extra_loop
if "%~1"=="" exit /b 0
set EXTRA_ARGS=%EXTRA_ARGS% %1
shift
goto :collect_extra_loop

:show_help
echo ============================================================================
echo   MO_DEMO_CAMERA_AI.cmd - Trinh mo demo Camera AI 5 hanh vi (CPU / Offline)
echo ============================================================================
echo   Mien tru trach nhiem:
echo     AI chi dua dau hieu ho tro giam thi - khong ket luan gian lan.
echo.
echo   Cach dung:
echo     MO_DEMO_CAMERA_AI.cmd --help
echo         Hien huong dan nay ^(khong mo webcam^).
echo.
echo     MO_DEMO_CAMERA_AI.cmd --check
echo         Kiem tra model 5 hanh vi va cau hinh CPU ^(khong mo webcam^).
echo.
echo     MO_DEMO_CAMERA_AI.cmd --camera 0
echo         Mo webcam truc tiep ^(bat buoc truyen chi so 0, 1, ...^).
echo         Tuy chon them: --conf 0.45 --iou 0.45 --min-hits 2 ^(truyen o cuoi lenh^).
echo         Nguong rieng tung lop: --class-conf "passingNotes=0.25,remote=0.45,cell_phone=0.22"
echo         Xac nhan canh bao: --alert-confirm-frames 3 --alert-confirm-seconds 1.0
echo                            --alert-cooldown 5.0 --save-alert-evidence
echo         Vat tra cuu ^(Dien thoai/Cam tay/Sach^): --object-detector auto^|on^|off
echo                            --device-profile exam_items^|exam_clean^|handheld^|phone --object-conf 0.25
echo                            --object-imgsz 640 --object-roi-crop on^|off --object-every-n 3
echo         Giay thi ^& giay nho nghi van: --paper-detector on^|off --paper-every-frame on^|off --paper-max-ratio 0.55
echo                            --desk-roi "0.05,0.40,0.95,1.0" ^(luon boc dau ngoac kep voi gia tri co , hoac =^)
echo         Bat nhanh vat the ^(Wave 5^): --object-confirm-frames 2 --object-confirm-seconds 0.15
echo                            --fast-burst on^|off --desk-motion-trigger on^|off
echo         Goi cau hinh nhanh ^& theo doi tung nguoi: --preset default^|recommended^|exam_fast^|exam_research --track-persons on^|off
echo         Nghien cuu Wave 6 ^(MM-RED + Proactive^): --evasive-detector on^|off --proactive-desk-crop on^|off --paper-veto on^|off --seat-anchor on^|off --cpu-budget-ms 70
echo.
echo     MO_DEMO_CAMERA_AI.cmd --video "E:\duong_dan\demo_backup_5behaviors.avi"
echo         Chay che do video demo du phong ^(luon hien nhan NGUON: VIDEO DEMO DU PHONG^).
echo         Them co --once, --conf, --iou, --min-hits, --save-alert-evidence hoac --capture-clean-frames.
echo.
echo   Phim dieu khien trong cua so hien thi:
echo     Q hoac Esc : Thoat va luu session.json vao 03_user\outputs\
echo     Space      : Tam dung / tiep tuc hien thi
echo     S          : Chup anh kem HUD vao 03_user\outputs\realtime_...\snapshots\
echo     C          : Luu anh goc ^(khong HUD/box^) vao 03_user\outputs\realtime_...\captured_raw\
echo.
echo   Phuong an du phong khi mat camera:
echo     Neu webcam mat ket noi, man hinh se hien canh bao "MAT KET NOI CAMERA"
echo     thay vi treo/vang; hoac chuyen ngay sang lenh --video o tren.
exit /b 0
