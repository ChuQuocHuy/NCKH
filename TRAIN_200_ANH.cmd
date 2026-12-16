@echo off
setlocal
set "PROJECT=E:\Mo_Hinh_Train"
set "PYTHON=%PROJECT%\.venv\Scripts\python.exe"
set "RUNNER=%PROJECT%\01_code\outputs\finetune_stable_20261126_073734_UTC\run_authorized_training.py"
set "DATA=%PROJECT%\04_datasets\clean\trial_200_20261128_105630_778843_UTC\data.yaml"
set "TEMP=%PROJECT%\01_code\.runtime\temp"
set "TMP=%TEMP%"
set "TMPDIR=%TEMP%"
set "PYTHONDONTWRITEBYTECODE=1"
if /I "%~1"=="--help" goto :help
if /I "%~1"=="--check" goto :check
if not "%~1"=="" exit /b 2
if not exist "%PYTHON%" exit /b 2
if not exist "%RUNNER%" exit /b 2
if not exist "%DATA%" exit /b 2
"%PYTHON%" -B "%PROJECT%\01_code\main.py" train-status --check-lock
if errorlevel 1 exit /b %ERRORLEVEL%
echo DIAGNOSTIC TRIAL: exactly 200 train images, 122 frozen validation images.
echo Existing approved batch labels retained; no new reboxing or visual review.
echo CPU threads=2 batch=2 imgsz=416 max_epochs=30 patience=5.
echo New run from Pilot, no resume, no selected-model promotion.
"%PYTHON%" -B -u "%RUNNER%" --data "%DATA%" --expect-train-images 200 --epochs 30 --patience 5
exit /b %ERRORLEVEL%
:check
"%PYTHON%" -B -u "%RUNNER%" --data "%DATA%" --expect-train-images 200 --epochs 30 --patience 5 --check
exit /b %ERRORLEVEL%
:help
echo TRAIN_200_ANH.cmd [--check ^| --help]
echo No argument: run one diagnostic fine-tuning trial on exactly 200 existing images.
echo [LEGACY] Legacy diagnostic wrapper; prefer: 01_code\main.py finetune-run --help
exit /b 0
