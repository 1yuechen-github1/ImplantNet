@echo off
setlocal enabledelayedexpansion

set PY=python
set SCRIPT=train.py

set COMMON=--num_epochs 400 --val_every 2 --batch_size 8 ^
 --results_dir dataset\\nnUNet_trained_models\\2026-12-15_results_dir ^
 --dataset_dir dataset\\nnUNet_raw\\Dataset003_Implant ^
 --pt_dir dataset\\nnUNet_trained_models\\2026-12-15_results_dir\\pt_cache ^
 --num_workers 0

REM 每行：task  model
set NETWORKS=^
 UNETR unetr;^
 V-Net vnet;^
 3DU-Net 3dunet;^
 Residual 3D U-Net resunet;^

for %%A in (%NETWORKS%) do (
    for /f "tokens=1,2 delims=;" %%T in ("%%A") do (
        echo.
        echo ============================================================
        echo RUN: %%T  (model=%%U)
        echo ============================================================
        %PY% %SCRIPT% --task %%T --model %%U %COMMON%
        if errorlevel 1 (
            echo [FAILED] %%T
            exit /b 1
        )
        echo [DONE] %%T
    )
)

echo.
echo ALL DONE.
pause