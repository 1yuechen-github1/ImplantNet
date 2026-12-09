import SimpleITK as sitk
import os
import random
import argparse
import json
import gc
import csv
import re
from skimage.transform import rescale
from data_utils import *
import cv2


def get_args_parser():
    parser = argparse.ArgumentParser('', add_help=False)
    parser.add_argument('--data_path', type=str, default='ImplantNet-main/ImplantData/data/2_UP') # 1_LP 2_UP 3_UF
    parser.add_argument('--task', type=str, default='2_UP')
    parser.add_argument('--spacing', type=float, default=0.3)
    parser.add_argument('--patch_size', type=int, default=96)
    parser.add_argument('--displacement', type=int, default=22)
    parser.add_argument('--roi_z_offset', type=int, default=50,
                        help='沿 Z 方向上移 ROI 中心的体素数，负数表示下移')
    parser.add_argument('--random_seed', type=int, default=21)
    parser.add_argument('--results_path', type=str, default='datasets/ImplantGeneration')

    return parser

def make_dataset(args) :
    # cbct 目录 
    cbct_data_path = [item.path for item in os.scandir(f"{args.data_path}/cbct") if item.is_dir()]
    cbct_data_path.sort()
    # 种植钉目录
    stl_data_path = [item.path for item in os.scandir(f"{args.data_path}/STL") if item.is_file()]
    stl_data_path.sort()
    # 舍管目录
    guide_data_path = [item.path for item in os.scandir(f"{args.data_path}/nrrd") if item.is_file()]
    guide_data_path.sort()

    assert len(cbct_data_path) == len(stl_data_path), "data number not aligned!"
    assert len(cbct_data_path) == len(guide_data_path), "guide data number not aligned!"

    args.results_path = os.path.join(args.results_path, args.task)
    dataset_name = args.task[2:]

    data_id = []
    train_split = []
    val_split = []
    spacing_dict = {}
    window_dict = {}
    width_dict = {}
    implant_num_dict = {}
    with open(f'{args.data_path}/metadata.csv', mode='r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        has_is_test = 'isTest' in reader.fieldnames
        for row in reader:
            id = row['ID'].zfill(3)
            data_id.append(id)
            spacing_dict[id] = float(row['Spacing'])
            window_dict[id] = float(row['Window'])
            width_dict[id] = float(row['Width'])
            implant_num_dict[id] = int(row['ImplantNum'])
            if has_is_test :
                if int(row["isTest"]) == 1:
                    val_split.append(id)
                else :
                    train_split.append(id)
    if not has_is_test :
        random.seed(args.random_seed)
        random.shuffle(data_id)
        train_split = data_id[:round(0.8*len(data_id))]
        val_split = data_id[round(0.8*len(data_id)):]
    
    splits_final = {"train":[],"val":[]}
    metadata = {}

    os.makedirs(os.path.join(args.results_path, "imagesTr"), exist_ok=True)
    os.makedirs(os.path.join(args.results_path, "imagesTs"), exist_ok=True)
    os.makedirs(os.path.join(args.results_path, "labelsTr"), exist_ok=True)
    os.makedirs(os.path.join(args.results_path, "labelsTs"), exist_ok=True)
    
    for it in range(len(cbct_data_path)) :
        # get dicom file and pcd file
        cbct_path = cbct_data_path[it]
        stl_path = stl_data_path[it]
        guide_path = guide_data_path[it]
        basename = os.path.split(cbct_path)[-1]
        non_chinese = re.sub(r'_[\u4e00-\u9fff]+', '', basename)
        data_name = non_chinese
        if os.path.isfile(os.path.join(args.results_path, f"imagesTr", f"IMPLANT_{data_name}_0000.nii.gz")):
            print(f"IMPLANT_{data_name} already exists, skipping...")
            continue
        if os.path.isfile(os.path.join(args.results_path, f"imagesTs", f"IMPLANT_{data_name}_0000.nii.gz")):
            print(f"IMPLANT_{data_name} already exists, skipping...")
            continue

        is_test = False
        if data_name in train_split:
            splits_final["train"].append(f"IMPLANT_{dataset_name}_{data_name}")
        if data_name in val_split:
            splits_final["val"].append(f"IMPLANT_{dataset_name}_{data_name}")
            is_test = True
        
        dicom = get_dcm_3d_array(cbct_path)
        if spacing_dict[data_name] != args.spacing:
            dicom = rescale(dicom, spacing_dict[data_name] / args.spacing, order=1, preserve_range=True)
        dicom = window_transform_3d(dicom, window_width=width_dict[data_name], window_center=window_dict[data_name]).astype(np.uint8)
        implant_cfgs = [cylinder_transform(cfg, dicom.shape, args.spacing)
                        for cfg in get_stl_components(stl_path, implant_num_dict[data_name])]
        upper_center, lower_center, centroid, radius, length, direction = implant_cfgs[0]
        print(data_name, "implant count", len(implant_cfgs))
        
        print("upper", upper_center, "lower", lower_center)
        print("centroid", centroid, "direction", direction)
        print("radius", radius, "length", length)

        patch_size = args.patch_size + args.displacement * 2
        half_patch = int(args.patch_size / 2) + args.displacement

        # The guide is a NIfTI mask, so locate the ROI at the centroid of
        # its foreground voxels.  The CT may have been resampled above;
        # apply the same scale factor to the guide coordinates.
        guide_img = sitk.ReadImage(guide_path)
        guide_array = sitk.GetArrayFromImage(guide_img)
        guide_voxels = np.argwhere(guide_array > 0)
        if guide_voxels.size == 0:
            raise ValueError(f"Guide mask is empty: {guide_path}")
        guide_centroid = guide_voxels.mean(axis=0)
        if spacing_dict[data_name] != args.spacing:
            guide_centroid *= spacing_dict[data_name] / args.spacing
            guide_array = rescale(
                (guide_array > 0).astype(np.uint8),
                spacing_dict[data_name] / args.spacing,
                order=0, preserve_range=True, anti_aliasing=False,
            )
        # SimpleITK arrays use (z, y, x), so physical Z is array axis 0.
        midx = int(guide_centroid[0]) + args.roi_z_offset
        midy = int(guide_centroid[1]) 
        midz = int(guide_centroid[2])

        crop_start = np.array([midx, midy, midz]) - half_patch

        implant_part = np.zeros((patch_size, patch_size, patch_size), dtype=np.uint8)
        for _, _, center_i, radius_i, length_i, direction_i in implant_cfgs:
            implant_center = center_i - crop_start
            implant_part |= cylinder_render(implant_center, patch_size, direction_i, length_i, radius_i)

        def crop_with_padding(array):
            # Explicit source/destination slices avoid negative-index wrapping.
            result = np.zeros((patch_size, patch_size, patch_size), dtype=array.dtype)
            src_start = np.maximum(crop_start, 0)
            src_end = np.minimum(crop_start + patch_size, array.shape)
            if np.all(src_end > src_start):
                dst_start = src_start - crop_start
                dst_end = dst_start + src_end - src_start
                result[tuple(slice(a, b) for a, b in zip(dst_start, dst_end))] = array[
                    tuple(slice(a, b) for a, b in zip(src_start, src_end))]
            return result

        dicom_part = crop_with_padding(dicom)
        guide_part = crop_with_padding(guide_array > 0)
        # Background=0, implant=1, guide=2; implant wins at overlaps.
        label_part = np.zeros_like(implant_part, dtype=np.uint8)
        label_part[guide_part] = 2
        label_part[implant_part == 1] = 1
        
        if args.task == "1_LP" :
            class_name = "lower_post"
            class_label = 1
        if args.task == "2_UP" :
            class_name = "upper_post"
            class_label = 2
        if args.task == "3_UF" :
            class_name = "upper_front"
            class_label = 3
        metadata[f"IMPLANT_{dataset_name}_{data_name}"] = {
            "upper_center": upper_center.tolist(),
            "lower_center": lower_center.tolist(),
            "centroid": centroid.tolist(),
            "radius": float(radius),
            "length": float(length),
            "direction": direction.tolist(), 
            "patch_size": patch_size,
            "class_name": class_name,
            "class_label": class_label,
        }

        # write images
        dicom_part_img = sitk.GetImageFromArray(dicom_part)
        implant_part_img = sitk.GetImageFromArray(label_part)
        sitk.WriteImage(dicom_part_img, os.path.join(args.results_path, f"imagesTs", f"IMPLANT_{data_name}_0000.nii.gz"))
        sitk.WriteImage(implant_part_img, os.path.join(args.results_path, f"labelsTs", f"IMPLANT_{data_name}.nii.gz"))        

        # os.makedirs(os.path.join(args.results_path, "combine_slices", data_name), exist_ok=True)
        # for i in range(dicom_part.shape[0]) :
        #     cross_sec_img = dicom_part[i, :, :]
        #     cross_sec_implant = implant_part[i, :, :]
        #     cross_sec_img[cross_sec_implant == 1] = 255
        #     cv2.imwrite(os.path.join(args.results_path, "combine_slices", data_name, f"cross_section_{i}.png"), cross_sec_img)
        
        print(data_name, spacing_dict[data_name], dicom_part.shape, implant_part.shape, os.path.split(cbct_path)[-1])
        print()
        gc.collect()
    
    with open(os.path.join(args.results_path, "splits_final.json"), 'w', encoding='utf-8') as sf:
        json.dump(splits_final, sf, indent=4)
    with open(os.path.join(args.results_path, "metadata.json"), 'w', encoding='utf-8') as sf:
        json.dump(metadata, sf, indent=4)


if __name__ == '__main__':

    parser = argparse.ArgumentParser('', parents=[get_args_parser()])
    args = parser.parse_args()

    make_dataset(args)
