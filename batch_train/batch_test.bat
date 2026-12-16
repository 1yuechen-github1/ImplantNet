@echo off
setlocal enabledelayedexpansion

set PY=python
set SCRIPT=ImplantNet\test.py
set DATASET_DIR=dataset\nnUNet_raw\Dataset001_Implant
set BASE_RESULTS=dataset\nnUNet_trained_models\2026-12-15_results_dir

for %%M in (
    "3DU-Net|unet3d|3DU-Net"
    "UNETR|unetr|UNETR"
    "V-Net|vnet|V-Net"
    "Residual 3D U-Net|resunet3d|Residual3DUNet"
) do (
    for /f "tokens=1,2,3 delims=|" %%A in ("%%~M") do (
        set TASK=%%A
        set MODEL=%%B
        set DIR=%%C

        echo.
        echo ============================================================
        echo RUN: !TASK! (model=!MODEL!)
        echo ============================================================
        %PY% %SCRIPT% ^
          --task "!TASK!" ^
          --model !MODEL! ^
          --num_epochs 400 ^
          --val_every 2 ^
          --batch_size 8 ^
          --num_workers 0 ^
          --results_dir %BASE_RESULTS%\!DIR! ^
          --dataset_dir %DATASET_DIR% ^
          --pt_dir %BASE_RESULTS%\!DIR!\weight ^
          --checkpoint %BASE_RESULTS%\!DIR!\weight\best.pt

        if errorlevel 1 (
            echo [FAILED] !TASK!
            exit /b 1
        )
        echo [DONE] !TASK!
    )
)

echo.
echo ALL DONE.
pause
exit /b 0