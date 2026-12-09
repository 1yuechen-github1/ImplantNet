# restore_patch_to_original_ct.py
import argparse
import SimpleITK as sitk
import datetime

import uuid

import os
import SimpleITK as sitk


def rebuild_nii(nii_ct, nii_mask, output_path=None, highlight_value=3000):
    """
    将 nii_mask 中大于 0 的位置，在原始 CT 中设为高亮值并保存为 .nii.gz。
    """
    original_ct = nii_ct
    restored = nii_mask
    mask = restored > 0
    original_ct[mask] = 3000
    sitk.WriteImage(original_ct, output_path)
    print(f"已保存: {output_path}")



def rebuild_CBCT(dcm_ct, nii_mask, output_dir, highlight_value=3000,
                 alpha=0.35):
    """
    将种植钉 mask 半透明叠加到 CBCT，并保存为 DICOM 切片序列。
    """
    if dcm_ct.GetSize() != nii_mask.GetSize():
        raise ValueError(
            f"CBCT 和 mask 尺寸不一致: {dcm_ct.GetSize()} != {nii_mask.GetSize()}"
        )

    ct = sitk.Cast(dcm_ct, sitk.sitkFloat32)
    mask = sitk.Cast(nii_mask == 2, sitk.sitkFloat32)

    # mask 外保留 CBCT，mask 内与高亮值混合。
    output = ct * (1.0 - alpha * mask) + highlight_value * alpha * mask
    output = sitk.Cast(output, sitk.sitkInt16)


    os.makedirs(output_dir, exist_ok=True)

    # 写每个 z 层为独立 DICOM 文件。
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()

    now = datetime.datetime.now()
    date = now.strftime("%Y%m%d")
    time = now.strftime("%H%M%S")
    series_uid = f"2.25.{uuid.uuid4().int}"

    # for z in range(output.GetDepth()):
    #     slice_image = output[:, :, z]

    #     slice_image.SetMetaData("0008|0060", "CT")
    #     slice_image.SetMetaData("0008|0020", date)
    #     slice_image.SetMetaData("0008|0030", time)
    #     slice_image.SetMetaData("0020|000e", series_uid)
    #     slice_image.SetMetaData("0020|0013", str(z + 1))

    #     writer.SetFileName(
    #         os.path.join(output_dir, f"IM_{z + 1:04d}.dcm")
    #     )
    #     writer.Execute(slice_image)

    spacing = output.GetSpacing()
    origin = output.GetOrigin()
    direction = output.GetDirection()

    for z in range(output.GetDepth()):
        slice_image = output[:, :, z]

        position = output.TransformIndexToPhysicalPoint((0, 0, z))

        slice_image.SetMetaData("0008|0060", "CT")
        slice_image.SetMetaData("0020|000e", series_uid)
        slice_image.SetMetaData("0020|0013", str(z + 1))

        # 保留体素大小与每张切片的真实空间位置
        slice_image.SetMetaData("0028|0030", f"{spacing[1]}\\{spacing[0]}")
        slice_image.SetMetaData("0018|0050", str(spacing[2]))
        slice_image.SetMetaData(
            "0020|0032",
            f"{position[0]}\\{position[1]}\\{position[2]}",
        )
        slice_image.SetMetaData(
            "0020|0037",
            f"{direction[0]}\\{direction[3]}\\{direction[6]}\\"
            f"{direction[1]}\\{direction[4]}\\{direction[7]}",
        )

        writer.SetFileName(os.path.join(output_dir, f"IM_{z + 1:04d}.dcm"))
        writer.Execute(slice_image)

        # sitk.WriteImage(restored, output_path) 



    print(f"已保存 DICOM CBCT 序列: {output_dir}")
    return output



def get_crop_start_and_padding(image_size, center, patch_size=128):
    """复现 make_implant_dataset.py 的裁剪位置，并处理越界 padding。"""
    half = patch_size // 2
    start = [int(center[i]) - half for i in range(3)]
    pad_lower = [max(0, -v) for v in start]
    start = [max(0, v) for v in start]

    # 原始图像中实际可复制的区域大小
    valid_size = [
        max(0, min(patch_size - pad_lower[i], image_size[i] - start[i]))
        for i in range(3)
    ]
    return start, pad_lower, valid_size




def read_cbct(cbct_dir):
    """递归寻找 cbct_dir 下最深的 DICOM 序列目录并读取。"""
    dicom_dirs = []

    for root, _, _ in os.walk(cbct_dir):
        series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(root)
        if series_ids:
            # 记录深度、目录、该目录内的 Series UID
            depth = root.count(os.sep)
            dicom_dirs.append((depth, root, series_ids))
            print("dicom_dirs",dicom_dirs)
    # 优先读取最深层目录；同一目录有多个序列时取切片数最多的那个。
    _, dicom_dir, series_ids = max(dicom_dirs, key=lambda item: item[0])

    best_series_id = max(
        series_ids,
        key=lambda series_id: len(
            sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
                dicom_dir, series_id
            )
        ),
    )

    file_names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
        dicom_dir, best_series_id
    )

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(file_names)
    image = reader.Execute()

    return image



def restore_patch(original_ct_path, original_label_path, patch_path, output_path,
                  patch_size=128, background_value=0):
    # original_ct = sitk.ReadImage(original_ct_path)

    original_ct =  read_cbct(original_ct_path)
    original_ct_copy = original_ct
    original_label = sitk.ReadImage(original_label_path)
    patch = sitk.ReadImage(patch_path)

    expected_size = (patch_size, patch_size, patch_size)
    # if patch.GetSize() != expected_size:
    #     raise ValueError(f"输入 patch 尺寸应为 {expected_size}，实际为 {patch.GetSize()}")

    # 与 make_implant_dataset.py 一致：取标签 1 的质心作为裁剪中心
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(original_label)

    if stats.HasLabel(1):
        center_physical = stats.GetCentroid(1)
        center = original_ct.TransformPhysicalPointToIndex(center_physical)
    else:
        center = tuple(s // 2 for s in original_ct.GetSize())

    start, pad_lower, valid_size = get_crop_start_and_padding(
        original_ct.GetSize(), center, patch_size
    )

    # 创建与原始 CT 完全相同空间的空白图像
    restored = sitk.Image(original_ct.GetSize(), patch.GetPixelID())
    restored.CopyInformation(original_ct)
    restored = sitk.Add(restored, background_value)

    # patch 中跳过 padding 部分，只粘贴真正来自原 CT 的区域
    source_index = pad_lower
    source_size = valid_size

    if all(s > 0 for s in source_size):
        patch_valid = sitk.RegionOfInterest(
            patch,
            size=source_size,
            index=source_index,
        )

        restored = sitk.Paste(
            restored,
            patch_valid,
            sourceSize=source_size,
            sourceIndex=[0, 0, 0],
            destinationIndex=start,
        )

        sitk.WriteImage(restored, output_path +'nii.gz')    

    # rebuild_CBCT(original_ct_copy,restored, output_path)
    # rebuild_nii(original_ct_copy,restored, output_path)
    



# python lower_front_tooth_implant\ImplantNet\ImplantNet\ImplantNet-main\ImplantData_CY\image_rebuild.py 
# --original_ct lower_front_tooth_implant\ExperimentalResults\merge\test\CBCT   
# --original_label lower_front_tooth_implant\ExperimentalResults\merge\test\orig_labels 
# --patch lower_front_tooth_implant\ExperimentalResults\merge\test\labelsTs\ai  
# --output lower_front_tooth_implant\ExperimentalResults\merge\test\output

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Restore a 128x128x128 patch to original CT space.")
    parser.add_argument("--original_ct", required=True,help="原始 imagesTr CT 文件")
    parser.add_argument("--original_label", required=True,help="原始 labelsTr 文件，用于计算裁剪中心")
    parser.add_argument("--patch", required=True,help="待还原的 128x128x128 图像或预测结果")
    parser.add_argument("--output", required=True,help="输出的原尺寸 nii/nii.gz 文件")
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--background_value", type=float, default=0)
    args = parser.parse_args()


    original_ct_files = [item.path for item in os.scandir(f"{args.original_ct}") if item.is_dir()]
    original_label_files = [item.path for item in os.scandir(f"{args.original_label}") if item.is_file()]
    patch_files = [item.path for item in os.scandir(f"{args.patch}") if item.is_file()]
    
    for i in range(len(original_ct_files)):
        original_ct_file = os.path.join(original_ct_files[i])
        original_label_file = os.path.join(original_label_files[i])
        patch_file = os.path.join(patch_files[i])
        file_name = os.path.basename(patch_files[i])[0:-6]
        output =  os.path.join(args.output,file_name)
        restore_patch(
            original_ct_file,
            original_label_file,
            patch_file,
            output,
            args.patch_size,
            args.background_value,
        )
        print(original_ct_files[i],' done!')