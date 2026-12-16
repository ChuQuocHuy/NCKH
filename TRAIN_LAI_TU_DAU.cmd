@echo off
setlocal
rem Guard exit codes are captured outside parenthesized blocks.
set "WORKSPACE=%~dp0"
if "%WORKSPACE:~-1%"=="\" set "WORKSPACE=%WORKSPACE:~0,-1%"
set "PYTHON=E:\Mo_Hinh_Train\.venv\Scripts\python.exe"
set "TRAIN_STATUS_CLI=%WORKSPACE%\01_code\main.py"
set "TARGET_CMD=E:\Mo_Hinh_Train\04_datasets\clean\user_confirmed_1820_20261126_070836_UTC\CHAY_TRAIN.cmd"
if /I "%~1"=="--help" goto :usage
if /I "%~1"=="-h" goto :usage
if /I "%~1"=="/?" goto :usage
if /I "%~1"=="--status" goto :status
if /I "%~1"=="--check" goto :check
if not "%~1"=="" goto :bad_arg
if not exist "%PYTHON%" goto :missing_dependency
if not exist "%TRAIN_STATUS_CLI%" goto :missing_dependency
if not exist "%TARGET_CMD%" goto :missing_dependency
"%PYTHON%" -B "%TRAIN_STATUS_CLI%" train-status --outputs-dir "%WORKSPACE%\01_code\outputs" --check-lock >nul 2>&1
set "GUARD_EXIT=%ERRORLEVEL%"
if "%GUARD_EXIT%"=="3" goto :blocked
if not "%GUARD_EXIT%"=="0" goto :guard_failed
call "%TARGET_CMD%"
exit /b %ERRORLEVEL%
:status
if not exist "%PYTHON%" goto :missing_dependency
if not exist "%TRAIN_STATUS_CLI%" goto :missing_dependency
"%PYTHON%" -B "%TRAIN_STATUS_CLI%" train-status --outputs-dir "%WORKSPACE%\01_code\outputs"
exit /b %ERRORLEVEL%
:check
if not exist "%TARGET_CMD%" goto :missing_dependency
call "%TARGET_CMD%" --check
exit /b %ERRORLEVEL%
:blocked
echo [CHAN] Phat hien train hoac lock. Khong khoi chay luot thu hai.
exit /b 3
:guard_failed
echo [LOI] Kiem tra train that bai, exit %GUARD_EXIT%. Khong khoi chay.
exit /b %GUARD_EXIT%
:missing_dependency
echo [LOI] Thieu Python, CLI giam sat hoac file train. Khong khoi chay.
exit /b 2
:bad_arg
echo [LOI] Tham so khong hop le: %~1
exit /b 2
:usage
echo Su dung: TRAIN_LAI_TU_DAU.cmd [--check ^| --status ^| --help]
echo Khong tham so: luot moi tu epoch 1, khong resume; chi chay neu guard dat.
echo [LEGACY] Launcher cu chi giu tuong thich; uu tien dung: 01_code\main.py finetune-run --help
exit /b 0
