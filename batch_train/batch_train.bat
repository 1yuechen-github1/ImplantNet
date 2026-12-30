@echo off
setlocal

set PY=python
set SCRIPT=ImplantNet-final\ImplantNet\train.py

set COMMON=--num_epochs 250 --val_every 2 --batch_size 8 ^
 --results_dir dataset\\nnUNet_trained_models\\2026-12-30_results_dir ^
 --dataset_dir dataset\\nnUNet_raw\\Dataset017_implant ^
 --pt_dir dataset\\nnUNet_raw\\Dataset017_implant\\pt_cache ^
 --num_workers 0

REM ===== 每个网络一行：call :run "task" model =====
call :run "3DU-Net" unet3d
call :run "UNETR" unetr
call :run "V-Net" vnet
call :run "Residual 3D U-Net" resunet3d

echo.
echo ALL DONE.
pause
exit /b 0

:run
echo.
echo ============================================================
echo RUN: %~1  (model=%~2)
echo ============================================================
%PY% %SCRIPT% --task "%~1" --model %~2 %COMMON%
if errorlevel 1 (
    echo [FAILED] %~1
    exit /b 1
)
echo [DONE] %~1
exit /b 0