@echo off
setlocal
REM Usage: export_kfold_val.bat "python.exe" "dataset_dir" "kfold_output_dir" [folds] [model]
if "%~3"=="" (
    echo Usage: %~nx0 "python.exe" "dataset_dir" "kfold_output_dir" [folds] [model]
    exit /b 1
)
set "KFOLD_COUNT=%~4"
if not defined KFOLD_COUNT set "KFOLD_COUNT=10"
set "KFOLD_MODEL=%~5"
if not defined KFOLD_MODEL set "KFOLD_MODEL=unet3d"
"%~1" "%~dp0..\train_kfold.py" --resume --dataset_dir "%~2" --output_dir "%~3" --folds %KFOLD_COUNT% --model %KFOLD_MODEL%
exit /b %errorlevel%
