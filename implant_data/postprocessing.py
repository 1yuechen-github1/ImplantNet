import os
import argparse
import csv
import json
import re
import numpy as np
import pydicom
import SimpleITK as sitk
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from skimage.transform import rescale
from data_utils import *


def get_args_parser():
    parser = argparse.ArgumentParser('', add_help=False)
    parser.add_argument('--data_path', type=str, default='./../ImplantData/3_UF', help='包含 predict 子目录的数据目录')
    parser.add_argument('--spacing', type=float, default=0.3)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--min_component_voxels', type=int, default=10)
    parser.add_argument('--guide_dir', type=str, default=None,
                        help='舌管 NIfTI 所在目录，标签值 2 表示舌管')
    parser.add_argument('--safe_distance_mm', type=float, default=2.0)
    parser.add_argument('--results_path', type=str, default='results/ImplantGeneration_UNet_3_UF')

    return parser


def case_id(path):
    stem = os.path.basename(path)
    if stem.lower().endswith('.nii.gz'):
        stem = stem[:-7]
    else:
        stem = os.path.splitext(stem)[0]
    numbers = re.findall(r'\d+', stem)
    return numbers[-1].lstrip('0') or '0' if numbers else stem.lower()


def physical_from_zyx(points_zyx, image):
    """将数组索引 (z,y,x) 转换为毫米物理坐标 (x,y,z)\u3002"""
    xyz = np.asarray(points_zyx, dtype=np.float64)[:, ::-1]
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    return (xyz * spacing) @ direction.T + origin


def cylinder_mask(shape, reference, center_mm, axis_mm, length_mm, radius_mm):
    """按照参考图像的空间信息，将有限长圆柱栅格化为掩膜。"""
    spacing_xyz = np.asarray(reference.GetSpacing(), dtype=np.float64)
    direction_matrix = np.asarray(reference.GetDirection(), dtype=np.float64).reshape(3, 3)
    origin = np.asarray(reference.GetOrigin(), dtype=np.float64)
    center_xyz = direction_matrix.T @ (center_mm - origin) / spacing_xyz
    center_zyx = center_xyz[::-1]
    extent = int(np.ceil((length_mm / 2 + radius_mm) / min(spacing_xyz))) + 2
    lo = np.maximum(np.floor(center_zyx - extent).astype(int), 0)
    hi = np.minimum(np.ceil(center_zyx + extent + 1).astype(int), np.asarray(shape))
    if np.any(hi <= lo):
        return np.zeros(shape, dtype=bool)
    zz, yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    xyz = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3)
    phys = (xyz * spacing_xyz) @ direction_matrix.T + origin
    relative = phys - center_mm
    axial = relative @ axis_mm
    radial_sq = np.sum(relative * relative, axis=1) - axial * axial
    local = ((np.abs(axial) <= length_mm / 2)
             & (radial_sq <= radius_mm ** 2)).reshape(tuple(hi - lo))
    mask = np.zeros(shape, dtype=bool)
    mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = local
    return mask


def minimum_mask_distance_mm(mask, canal_distance_mm):
    points = np.where(mask)
    if not points[0].size:
        return np.inf
    return float(canal_distance_mm[points].min())


def main(args) :
    # 读取模型输出目录中的所有预测 NIfTI，并按文件名排序，保证处理顺序稳定。
    predict_path = [item.path for item in os.scandir(f"{args.data_path}/predict") if item.is_file()]
    predict_path.sort()
    guide_dir = args.guide_dir 
    guide_paths = [os.path.join(guide_dir, name) for name in os.listdir(guide_dir)
                   if name.lower().endswith(('.nii.gz', '.nii'))]
    # 将病例编号映射到舌管标注文件，后面按预测文件名匹配对应舌管。
    guide_by_id = {case_id(path): path for path in guide_paths}
    
    os.makedirs(os.path.join(args.results_path, "standard_implant"), exist_ok=True)
    
    for it in range(len(predict_path)) :
        data_name = os.path.basename(predict_path[it])

        # 读取预测概率/标签图，并通过阈值提取前景区域。
        predict_img = sitk.ReadImage(predict_path[it])
        predict = sitk.GetArrayFromImage(predict_img)
        foreground = predict
        # print(f"{np.unique(predict)} {data_name}: shape={predict.shape}, spacing={predict_img.GetSpacing()}")
        # foreground = predict > args.threshold

        # 使用 26 邻域查找三维连通区域，每个候选区域视为一颗种植体。
        # 小于最小体素数的噪声区域被过滤，最多保留两个最大区域。
        components, component_count = ndimage.label(
            foreground, structure=np.ones((3, 3, 3), dtype=np.uint8)
        )
        sizes = np.bincount(components.ravel())
        candidates = [i for i in range(1, len(sizes))
                      if sizes[i] >= args.min_component_voxels]
        candidates.sort(key=lambda i: sizes[i], reverse=True)
        candidates = candidates[:2]
        if not candidates:
            raise ValueError(f"{data_name}: no foreground components found")

        guide_path = guide_by_id.get(case_id(data_name))
        guide_img = sitk.ReadImage(guide_path)
        # 预测图和舌管图要求尺寸一致；这里假定二者 voxel 索引已经对齐，
        # 只统一 spacing 元数据，不对舌管数组重新采样。
        guide_img.SetSpacing(predict_img.GetSpacing())
        canal = sitk.GetArrayFromImage(guide_img) == 2
        if not np.any(canal):
            raise ValueError(f"{guide_path}: no voxels with label 2 (canal)")
        # 计算每个 voxel 到舌管的物理距离，并建立舌管物理坐标的 KD-tree，
        # 后者用于判断种植体哪一端离舌管更远。
        spacing_zyx = predict_img.GetSpacing()[::-1]
        canal_distance = distance_transform_edt(~canal, sampling=spacing_zyx)
        guide_mm = physical_from_zyx(np.argwhere(canal), predict_img)
        canal_tree = cKDTree(guide_mm)

        # 输出标准种植体二值掩膜，0 表示背景，1 表示种植体。
        standard_array = np.zeros(predict.shape, dtype=np.uint8)
        # 直径始终为 3.3 mm；长度变化不会改变半径，截面始终为圆形。
        implant_radius_mm = 3.3 / 2.0 / args.spacing
        lengths_mm = (14.0 / args.spacing, 12.0 / args.spacing, 10.0 / args.spacing, 8.0 / args.spacing)
        for component_id in candidates:
            # 将当前连通区域的所有 voxel 转换到物理坐标。
            points = np.argwhere(components == component_id).astype(np.float32)
            points_mm = physical_from_zyx(points, predict_img)
            centroid_mm = points_mm.mean(axis=0)
            # 用 PCA/SVD 拟合种植体主轴，并投影得到两端点。
            _, _, vh = np.linalg.svd(points_mm - centroid_mm, full_matrices=False)
            axis = vh[0]
            axis /= np.linalg.norm(axis)
            projections = (points_mm - centroid_mm) @ axis
            low, high = projections.min(), projections.max()
            endpoint_low = centroid_mm + axis * low
            endpoint_high = centroid_mm + axis * high
            # 比较两端到舌管的距离，固定远离舌管的一端，
            # 再从靠近舌管的一端逐步尝试 14、12、10、8 mm 的长度。
            dist_low = canal_tree.query(endpoint_low, k=1)[0]
            dist_high = canal_tree.query(endpoint_high, k=1)[0]
            anchor_high = dist_high >= dist_low
            far_endpoint = endpoint_high if anchor_high else endpoint_low

            chosen_length = lengths_mm[-1]
            chosen_distance = None
            chosen_mask = None
            initial_distance = None
            for length_mm in lengths_mm:
                # 根据固定端点、主轴方向和候选长度计算圆柱中心。
                center_mm = (far_endpoint - axis * length_mm / 2.0 if anchor_high
                             else far_endpoint + axis * length_mm / 2.0)
                candidate_mask = cylinder_mask(
                    predict.shape, predict_img, center_mm, axis, length_mm, implant_radius_mm
                )
                distance_mm = minimum_mask_distance_mm(candidate_mask, canal_distance)
                if initial_distance is None:
                    initial_distance = distance_mm
                chosen_length, chosen_distance, chosen_mask = length_mm, distance_mm, candidate_mask
                if distance_mm >= args.safe_distance_mm or length_mm == lengths_mm[-1]:
                    break
            # 将满足安全距离的最后一个候选圆柱写入输出掩膜。
            standard_array[chosen_mask] = 1
            print(f"{data_name} component {component_id}: "
                  f"canal distance={initial_distance:.2f} mm, "
                  f"after adjustment={chosen_distance:.2f} mm")

        # 把 NumPy 掩膜恢复为 NIfTI，并复制预测图的空间元数据后保存。
        standard_img = sitk.GetImageFromArray(standard_array)
        standard_img.CopyInformation(predict_img)
        sitk.WriteImage(standard_img, os.path.join(args.results_path, "standard_implant", data_name))

        print(f"{data_name}: {component_count} components found")


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Make standard cylinder from segmentation results', parents=[get_args_parser()])
    args = parser.parse_args()

    main(args)
