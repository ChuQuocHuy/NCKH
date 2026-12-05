@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>nul
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"
set "ENTRY=%ROOT%01_code\main.py"
set "TEMP=%ROOT%01_code\.runtime\temp"
set "TMP=%TEMP%"
set "TMPDIR=%TEMP%"
set "PYTHONDONTWRITEBYTECODE=1"
if /I "%~1"=="--help" goto :help
if "%~1"=="" goto :help
if not exist "%PY%" exit /b 2
if not exist "%ENTRY%" exit /b 2
if not "%~3"=="" goto :help
if "%~2"=="" goto :auto
"%PY%" -B -u "%ENTRY%" clean --source "%~1" --mapping "%~2" --execute
exit /b %ERRORLEVEL%
:auto
"%PY%" -B -u "%ENTRY%" clean --source "%~1" --execute
exit /b %ERRORLEVEL%
:help
echo LAM SACH DATASET - 5 HANH VI
echo.
echo PowerShell: .\LAM_SACH_DATASET.cmd "E:\dataset_moi.zip"
echo Hoac:       .\LAM_SACH_DATASET.cmd "E:\dataset_moi" "E:\mapping.json"
echo Co the keo tha file ZIP/thu muc YOLO len file .cmd nay.
echo.
echo Dau vao: YOLO detection, data.yaml, images/ va labels/. Khong tu doi COCO/VOC/polygon.
echo Dau ra: 04_datasets\clean\incoming_filtered\filtered_UTC\
echo Nguon giu nguyen. Chi xuat ban sao can duyet, khong train va khong xac nhan nhan thay ban.
echo Neu ten lop khac: sua reports\MAPPING_TEMPLATE.json, luu thanh mapping rieng roi chay lai.
echo Dung Python CLI clean --help de xem che do chi kiem tra, khong xuat anh.
exit /b 0
