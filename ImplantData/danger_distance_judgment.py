# -*- coding: utf-8 -*-
"""label 1 可包含多个种植体：先按3D连通域分离，再逐个判断距离并自动换小号。"""

import os
from itertools import product
import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

LENGTH_CANDIDATES = [14, 12, 10, 8]
NAIL_DIAMETER = 3.3
DIST_THRESHOLD = 2.0
LABEL_NAIL = 1
LABEL_PIPE = 2
MIN_COMPONENT_VOXELS = 10  # 小于该体素数的连通域视为噪声；不需要过滤可改成1


def get_label_points(mask, label, affine):
    ijk = np.argwhere(mask == label)
    if len(ijk) == 0:
        return ijk, np.empty((0, 3), dtype=float)
    return ijk, nib.affines.apply_affine(affine, ijk)


def split_nail_components(mask):
    """使用26邻域将label 1分成多个种植体，按体素数从大到小排序。"""
    structure = ndimage.generate_binary_structure(3, 3)
    component_map, count = ndimage.label(mask == LABEL_NAIL, structure=structure)
    components = []
    for component_id in range(1, count + 1):
        component = component_map == component_id
        voxel_count = int(np.count_nonzero(component))
        if voxel_count >= MIN_COMPONENT_VOXELS:
            components.append(component)
        else:
            print(f"忽略小连通域：{voxel_count}体素")
    components.sort(key=np.count_nonzero, reverse=True)
    return components


def fit_cylinder(xyz):
    if len(xyz) < 3:
        raise ValueError("种植体体素点过少，无法进行PCA拟合")
    center = xyz.mean(axis=0)
    centered = xyz - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    axis = axis / np.linalg.norm(axis)
    t = centered @ axis
    radial = centered - np.outer(t, axis)
    radial_dist = np.linalg.norm(radial, axis=1)
    return {
        "center": center,
        "axis": axis,
        "radius": float(np.percentile(radial_dist, 95)),
        "height": float(t.max() - t.min()),
        "t_min": float(t.min()),
        "t_max": float(t.max())
    }


def min_distance(points_a, points_b):
    if len(points_a) == 0 or len(points_b) == 0:
        return np.inf
    tree = cKDTree(points_b)
    distances, _ = tree.query(points_a, k=1)
    return float(distances.min())


def match_standard_length(height):
    return min(LENGTH_CANDIDATES, key=lambda length: abs(length - height))


def cylinder_range_for_length(cylinder, pipe_xyz, length):
    end_min = cylinder["center"] + cylinder["axis"] * cylinder["t_min"]
    end_max = cylinder["center"] + cylinder["axis"] * cylinder["t_max"]
    distance_to_min = min_distance(end_min[None, :], pipe_xyz)
    distance_to_max = min_distance(end_max[None, :], pipe_xyz)

    if distance_to_min < distance_to_max:
        return cylinder["t_max"] - length, cylinder["t_max"]
    return cylinder["t_min"], cylinder["t_min"] + length


def rebuild_cylinder_mask(cylinder, t_lo, t_hi, radius, mask_shape, affine):
    center = cylinder["center"]
    axis = cylinder["axis"]
    endpoints = np.array([
        center + axis * t_lo,
        center + axis * t_hi
    ])

    world_min = endpoints.min(axis=0) - radius
    world_max = endpoints.max(axis=0) + radius
    inverse_affine = np.linalg.inv(affine)

    corners = np.array([
        world_min + (world_max - world_min) * np.array(corner)
        for corner in product((0, 1), repeat=3)
    ])
    corners_ijk = nib.affines.apply_affine(inverse_affine, corners)

    voxel_sizes = np.linalg.norm(affine[:3, :3], axis=0)
    padding = int(np.ceil(radius / voxel_sizes.min())) + 2

    lower = np.floor(corners_ijk.min(axis=0)).astype(int) - padding
    upper = np.ceil(corners_ijk.max(axis=0)).astype(int) + padding

    lower = np.maximum(lower, 0)
    upper = np.minimum(upper, np.array(mask_shape) - 1)

    if np.any(upper < lower):
        return np.zeros(mask_shape, dtype=bool)

    grids = np.mgrid[
        lower[0]:upper[0] + 1,
        lower[1]:upper[1] + 1,
        lower[2]:upper[2] + 1
    ]
    ijk = np.stack(grids, axis=-1).reshape(-1, 3)
    xyz = nib.affines.apply_affine(affine, ijk)

    displacement = xyz - center
    projection = displacement @ axis
    radial_vector = displacement - np.outer(projection, axis)
    radial_distance = np.linalg.norm(radial_vector, axis=1)

    inside = (
        (projection >= t_lo) &
        (projection <= t_hi) &
        (radial_distance <= radius)
    )

    result = np.zeros(mask_shape, dtype=bool)
    selected = ijk[inside]
    if len(selected) > 0:
        result[selected[:, 0], selected[:, 1], selected[:, 2]] = True
    return result


def pick_safe_nail_mask(component_mask, nail_xyz, cylinder, pipe_xyz, affine):
    matched_length = match_standard_length(cylinder["height"])
    original_distance = min_distance(nail_xyz, pipe_xyz)

    print(f"匹配原始长度：{matched_length} mm")
    print(f"当前种植体与管道最近距离：{original_distance:.2f} mm")

    if original_distance >= DIST_THRESHOLD:
        print("当前种植体满足安全距离，保留原始形状")
        return component_mask.copy(), matched_length, original_distance

    radius = NAIL_DIAMETER / 2.0
    candidate_lengths = [
        length for length in LENGTH_CANDIDATES
        if length <= matched_length
    ]

    if not candidate_lengths:
        candidate_lengths = [min(LENGTH_CANDIDATES)]

    shortest_mask = None
    shortest_length = None
    shortest_distance = np.inf

    for target_length in candidate_lengths:
        t_lo, t_hi = cylinder_range_for_length(
            cylinder, pipe_xyz, target_length
        )
        candidate_mask = rebuild_cylinder_mask(
            cylinder,
            t_lo,
            t_hi,
            radius,
            component_mask.shape,
            affine
        )

        candidate_ijk = np.argwhere(candidate_mask)
        candidate_xyz = nib.affines.apply_affine(affine, candidate_ijk)
        candidate_distance = min_distance(candidate_xyz, pipe_xyz)

        print(
            f"尝试长度：{target_length} mm，"
            f"与管道距离：{candidate_distance:.2f} mm"
        )

        shortest_mask = candidate_mask
        shortest_length = target_length
        shortest_distance = candidate_distance

        if candidate_distance >= DIST_THRESHOLD:
            print(f"长度{target_length} mm满足安全距离")
            return candidate_mask, target_length, candidate_distance

    print(
        f"最小种植体仍未达到{DIST_THRESHOLD} mm，"
        f"保留最小长度{shortest_length} mm"
    )
    return shortest_mask, shortest_length, shortest_distance


def process_one_file(input_path, output_path):
    name = os.path.basename(input_path)
    nii = nib.load(input_path)
    mask = np.rint(np.asanyarray(nii.dataobj)).astype(np.uint8)
    affine = nii.affine
    header = nii.header.copy()

    _, pipe_xyz = get_label_points(mask, LABEL_PIPE, affine)
    nail_components = split_nail_components(mask)

    print(f"\n处理文件：{name}")

    if not nail_components:
        print("没有检测到label 1种植体，跳过")
        return

    if len(pipe_xyz) == 0:
        print("没有检测到label 2管道，跳过")
        return

    print(f"检测到{len(nail_components)}个种植体")

    final_nail_mask = np.zeros(mask.shape, dtype=bool)
    results = []

    for index, component_mask in enumerate(nail_components, start=1):
        nail_ijk = np.argwhere(component_mask)
        nail_xyz = nib.affines.apply_affine(affine, nail_ijk)

        print(
            f"\n--- 种植体{index}/{len(nail_components)}，"
            f"体素数：{len(nail_ijk)} ---"
        )

        try:
            cylinder = fit_cylinder(nail_xyz)
        except ValueError as error:
            print(f"种植体{index}拟合失败：{error}，保留原始形状")
            final_nail_mask |= component_mask
            results.append((index, None, min_distance(nail_xyz, pipe_xyz)))
            continue

        print(f"拟合半径：{cylinder['radius']:.2f} mm")
        print(f"估计长度：{cylinder['height']:.2f} mm")
        print(f"重建直径：{NAIL_DIAMETER:.2f} mm")

        selected_mask, final_length, final_distance = pick_safe_nail_mask(
            component_mask,
            nail_xyz,
            cylinder,
            pipe_xyz,
            affine
        )

        if selected_mask is None or not np.any(selected_mask):
            print(f"种植体{index}重建结果为空，保留原始形状")
            selected_mask = component_mask
            final_distance = min_distance(nail_xyz, pipe_xyz)

        final_nail_mask |= selected_mask
        results.append((index, final_length, final_distance))

    new_mask = np.zeros(mask.shape, dtype=np.uint8)
    new_mask[final_nail_mask] = LABEL_NAIL

    # 管道优先，避免重建后的种植体覆盖label 2
    new_mask[mask == LABEL_PIPE] = LABEL_PIPE

    header.set_data_dtype(np.uint8)
    output_nii = nib.Nifti1Image(new_mask, affine, header)
    nib.save(output_nii, output_path)

    print("\n处理结果：")
    for index, final_length, final_distance in results:
        length_text = (
            f"{final_length} mm"
            if final_length is not None
            else "保留原始形状"
        )
        print(
            f"种植体{index}：最终长度={length_text}，"
            f"与管道最近距离={final_distance:.2f} mm"
        )

    print(f"保存至：{output_path}")


def batch_process(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    files = sorted(
        file_name for file_name in os.listdir(input_dir)
        if file_name.endswith(".nii.gz")
    )

    print(f"共发现{len(files)}个文件")

    for current_index, file_name in enumerate(files, start=1):
        print(f"\n========== {current_index}/{len(files)} ==========")
        input_path = os.path.join(input_dir, file_name)
        output_path = os.path.join(output_dir, file_name)

        try:
            process_one_file(input_path, output_path)
        except Exception as error:
            print(f"{file_name}处理失败：{error}")


if __name__ == "__main__":
    input_dir = (
        r"E:\CY\lower_front_tooth_implant\AblationTest\ROI\2_UP\merge\labelsTr"
    )
    output_dir = (
        r"E:\CY\lower_front_tooth_implant\AblationTest\ROI\2_UP\merge\labelsTr_distance_judgment"
    )
    batch_process(input_dir, output_dir)