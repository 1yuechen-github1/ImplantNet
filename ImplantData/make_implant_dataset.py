from pathlib import Path
import argparse
import csv
import os

import numpy as np
import SimpleITK as sitk
import vtk
from vtk.util import numpy_support



TARGET_SPACING = (0.3, 0.3, 0.3)


def resample_to_spacing(image, target_spacing=TARGET_SPACING, interpolator=None):
    old_spacing = np.array(image.GetSpacing(), dtype=np.float64)
    old_size = np.array(image.GetSize(), dtype=np.int64)
    target_spacing = np.array(target_spacing, dtype=np.float64)

    if np.allclose(old_spacing, target_spacing, atol=1e-4):
        return image

    # 保持物理范围不变，计算新的体素尺寸
    new_size = np.ceil(
        old_size * old_spacing / target_spacing
    ).astype(np.int64)

    if interpolator is None:
        interpolator = sitk.sitkLinear

    return sitk.Resample(
        image,
        [int(x) for x in new_size],
        sitk.Transform(),
        interpolator,
        image.GetOrigin(),
        [float(x) for x in target_spacing],
        image.GetDirection(),
        0,
        image.GetPixelID(),
    )

def read_csv_rows(csv_path):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_dicom_series(dicom_dir):
    dicom_dir = Path(dicom_dir)

    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))

    if not series_ids:
        raise FileNotFoundError(f"未找到 DICOM 序列: {dicom_dir}")

    # 默认读取第一组序列
    file_names = reader.GetGDCMSeriesFileNames(
        str(dicom_dir), series_ids[0]
    )
    reader.SetFileNames(file_names)

    image = reader.Execute()
    return sitk.Cast(image, sitk.sitkFloat32)


def resample_mask_to_reference(mask, reference):
    same_geometry = (
        mask.GetSize() == reference.GetSize()
        and np.allclose(mask.GetSpacing(), reference.GetSpacing())
        and np.allclose(mask.GetOrigin(), reference.GetOrigin())
        and np.allclose(mask.GetDirection(), reference.GetDirection())
    )

    if same_geometry:
        return sitk.Cast(mask > 0, sitk.sitkUInt8)

    return sitk.Cast(
        sitk.Resample(
            mask,
            reference,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        ) > 0,
        sitk.sitkUInt8,
    )


def read_vessel_mask(path, reference):
    mask = sitk.ReadImage(str(path))
    return resample_mask_to_reference(mask, reference)


def stl_to_mask(stl_path, reference):
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(stl_path))
    reader.Update()

    mesh = reader.GetOutput()
    if mesh.GetNumberOfPoints() == 0:
        raise RuntimeError(f"STL 没有有效点: {stl_path}")

    size_x, size_y, size_z = reference.GetSize()
    spacing = reference.GetSpacing()
    origin = reference.GetOrigin()

    # STL 转换通常要求 STL 与 CT 使用同一物理坐标系
    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(mesh)
    stencil.SetOutputOrigin(origin)
    stencil.SetOutputSpacing(spacing)
    stencil.SetOutputWholeExtent(
        0, size_x - 1,
        0, size_y - 1,
        0, size_z - 1,
    )
    stencil.Update()

    image = vtk.vtkImageData()
    image.SetDimensions(size_x, size_y, size_z)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)

    image.GetPointData().GetScalars().Fill(1)

    mask_filter = vtk.vtkImageStencil()
    mask_filter.SetInputData(image)
    mask_filter.SetStencilConnection(stencil.GetOutputPort())
    mask_filter.ReverseStencilOff()
    mask_filter.SetBackgroundValue(0)
    mask_filter.Update()

    vtk_array = mask_filter.GetOutput().GetPointData().GetScalars()
    arr = numpy_support.vtk_to_numpy(vtk_array)

    # VTK 顺序转换为 SimpleITK 的 z,y,x 数组
    arr = arr.reshape((size_z, size_y, size_x)).astype(np.uint8)

    mask = sitk.GetImageFromArray(arr)
    mask.CopyInformation(reference)
    return mask


def apply_window(image, window_center, window_width):
    image_np = sitk.GetArrayFromImage(image).astype(np.float32)

    # DICOM RescaleSlope
    # image_np *= float(slope)

    lower = float(window_center) - float(window_width) / 2.0
    upper = float(window_center) + float(window_width) / 2.0

    # 窗位窗宽裁剪
    image_np = np.clip(image_np, lower, upper)

    image_np = (image_np - lower) / (upper - lower) * 255
    image_np = image_np.astype(np.uint8)    

    output = sitk.GetImageFromArray(image_np)
    output.CopyInformation(image)
    return output


def bbox_from_mask(mask, margin=32):
    arr = sitk.GetArrayFromImage(mask) > 0
    coords = np.argwhere(arr)

    if len(coords) == 0:
        return None

    # coords 是 z,y,x
    z0, y0, x0 = coords.min(axis=0)
    z1, y1, x1 = coords.max(axis=0) + 1

    size_x, size_y, size_z = mask.GetSize()

    x0 = max(0, int(x0) - margin)
    y0 = max(0, int(y0) - margin)
    z0 = max(0, int(z0) - margin)

    x1 = min(size_x, int(x1) + margin)
    y1 = min(size_y, int(y1) + margin)
    z1 = min(size_z, int(z1) + margin)

    return {
        "index": [x0, y0, z0],
        "size": [x1 - x0, y1 - y0, z1 - z0],
    }


def crop_image(image, bbox):
    if bbox is None:
        return image

    return sitk.RegionOfInterest(
        image,
        size=bbox["size"],
        index=bbox["index"],
    )




def find_case_dir(cbct_dir: Path, case_id: str) -> Path:
    matches = sorted(
        p for p in cbct_dir.iterdir()
        if p.is_dir() and p.name.startswith(case_id)
    )

    if not matches:
        raise FileNotFoundError(
            f"找不到以 {case_id} 开头的病例目录: {cbct_dir}"
        )

    if len(matches) > 1:
        print(f"[警告] {case_id} 找到多个目录，使用: {matches[0]}")

    return matches[0]


def process_case(row, root_dir, output_root, margin):
    root_dir = Path(root_dir)
    case_id = row["id"].strip()
    implant_num = int(row["implant_num"].strip())
    cbct_dir = Path(root_dir) / "cbct"

    dicom_dir = cbct_dir /case_id
    vessel_path = root_dir / "nrrd" / f"{case_id}.nrrd"
    if not os.path.exists(vessel_path):
        vessel_path = root_dir / "nrrd" / f"{case_id}.nii"
    implant_path = root_dir / "stl" / f"{case_id}.stl"

    print(f"\n[{case_id}] 病例目录: {root_dir}")
    print(f"[{case_id}] DICOM: {dicom_dir}")
    print(f"[{case_id}] 舍管: {vessel_path}")
    print(f"[{case_id}] 种植体: {implant_path}")

    center = float(row["WindowCenter"])
    width = float(row["WindowWidth"])
    slope = float(row.get("RescaleSlope", 1.0) or 1.0)

    print(f"[{case_id}] 读取 DICOM")
    ct = read_dicom_series(dicom_dir)

    # CT 非 0.3 mm 时，先重采样到 0.3 mm
    ct = resample_to_spacing(ct,TARGET_SPACING,interpolator=sitk.sitkLinear,)

    print(f"[{case_id}] 读取舍管 mask")
    vessel_mask = read_vessel_mask(vessel_path, ct)

    print(f"[{case_id}] 转换 STL")
    implant_mask = stl_to_mask(implant_path, ct)

    print(f"[{case_id}] 应用窗位窗宽")
    ct_windowed = apply_window(
        ct,
        window_center=center,
        window_width=width,
        # slope=slope,
    )

    vessel_np = sitk.GetArrayFromImage(vessel_mask) > 0
    implant_np = sitk.GetArrayFromImage(implant_mask) > 0

    # 0=背景，1=种植体，2=舍管
    label_np = np.zeros_like(vessel_np, dtype=np.uint8)
    label_np[implant_np] = 1
    label_np[vessel_np] = 2

    label = sitk.GetImageFromArray(label_np)
    label.CopyInformation(ct)

    union_np = np.logical_or(vessel_np, implant_np).astype(np.uint8)
    union = sitk.GetImageFromArray(union_np)
    union.CopyInformation(ct)

    bbox = bbox_from_mask(union, margin=margin)

    ct_crop = crop_image(ct_windowed, bbox)
    label_crop = crop_image(label, bbox)
    vessel_crop = crop_image(vessel_mask, bbox)
    implant_crop = crop_image(implant_mask, bbox)

    case_out = Path(output_root) 
    case_out.mkdir(parents=True, exist_ok=True)

    os.makedirs(case_out / "imagesTr", exist_ok=True)
    os.makedirs(case_out / "labelsTr", exist_ok=True)
    # 训练图像和标签
    sitk.WriteImage(
        ct_crop,
        str(case_out /"imagesTr"/ f"IMPLANT_{case_id}_0000.nii.gz"),
    )
    sitk.WriteImage(
        label_crop,
        str(case_out /"labelsTr"/ f"IMPLANT_{case_id}.nii.gz"),
    )

    print(f"[{case_id}] 完成: {case_out}")



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cbct_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--margin",type=int,default=32,help="空间 ROI 外扩体素数",)
    args = parser.parse_args()

    csv_path = Path(args.cbct_dir) / "cbct_info.csv"
    rows = read_csv_rows(csv_path)

    required = {"id","WindowCenter","WindowWidth","RescaleSlope","spacing"}

    missing = required - set(rows[0].keys())
    if missing:
        raise ValueError(f"CSV 缺少列: {sorted(missing)}")

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    for row in rows:
        case_id = row["id"].strip()
        if os.path.exists(output_root / "imagesTr" / f"IMPLANT_{case_id}_0000.nii.gz"):
            print(f"[{case_id}] 已存在，跳过")
            continue
        process_case(
            row=row,
            root_dir=args.cbct_dir,
            output_root=output_root,
            margin=args.margin,
        )


if __name__ == "__main__":
    main()