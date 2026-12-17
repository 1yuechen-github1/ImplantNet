@echo off
setlocal

set "PY=python"
set "SCRIPT=%~dp0..\test.py"
set "DATA_ROOT=dataset"
if not exist "%DATA_ROOT%\nnUNet_raw\Dataset001_Implant" set "DATA_ROOT=%~dp0..\..\dataset"
set "DATASET_DIR=%DATA_ROOT%\nnUNet_raw\Dataset001_Implant"
set "BASE_RESULTS=%DATA_ROOT%\nnUNet_trained_models\2026-12-15_results_dir"

call :run "3DU-Net" unet3d || exit /b 1
call :run "UNETR" unetr || exit /b 1
call :run "Residual 3D U-Net" resunet3d || exit /b 1
call :run "V-Net" vnet || exit /b 1

echo.
echo ALL DONE.
pause
exit /b 0

:run
if not exist "%BASE_RESULTS%\%~1\weight\best.pt" (
    echo [FAILED] Missing checkpoint "%BASE_RESULTS%\%~1\weight\best.pt"
    exit /b 1
)
echo.
echo RUN: %~1  (model=%~2)
"%PY%" "%SCRIPT%" ^
    --task "%~1" ^
    --model %~2 ^
    --results_dir "%BASE_RESULTS%" ^
    --dataset_dir "%DATASET_DIR%" ^
    --num_workers 0
if errorlevel 1 (
    echo [FAILED] %~1
    exit /b 1
)
echo [DONE] %~1
exit /b 0
