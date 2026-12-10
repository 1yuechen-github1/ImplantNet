import os
import numpy as np
import nibabel as nib
from scipy.spatial import cKDTree


LENGTH_CANDIDATES = [14, 12, 10, 8]
DIST_THRESHOLD = 2.0  # mm


def get_mask_points(mask, label, affine):
    """
    返回 label 对应体素的物理坐标，单位 mm
    """
    ijk = np.argwhere(mask == label)

    if len(ijk) == 0:
        return ijk, np.empty((0, 3))

    xyz = nib.affines.apply_affine(affine, ijk)
    return ijk, xyz


def get_planting_nail_info(planting_xyz):
    """
    根据种植钉 mask 的物理坐标，估计圆柱体：
    - center: 中心点
    - axis: 主轴方向，单位向量
    - radius: 半径，mm
    - height: 高度，mm
    - t_min / t_max: 轴向投影范围
    """
    center = planting_xyz.mean(axis=0)

    points_centered = planting_xyz - center

    # PCA，最大方差方向作为圆柱轴向
    _, _, vh = np.linalg.svd(points_centered, full_matrices=False)
    axis = vh[0]
    axis = axis / np.linalg.norm(axis)

    # 每个点在轴向上的投影
    t = points_centered @ axis

    t_min = t.min()
    t_max = t.max()
    height = t_max - t_min

    # 点到主轴的垂直距离，用来估计半径
    projected = np.outer(t, axis)
    radial_vec = points_centered - projected
    radial_dist = np.linalg.norm(radial_vec, axis=1)

    # 用 95 分位数比 max 稳定，避免边界噪声
    radius = np.percentile(radial_dist, 95)

    return {
        "center": center,
        "axis": axis,
        "radius": radius,
        "height": height,
        "t_min": t_min,
        "t_max": t_max,
    }


def min_distance_between_points(points_a, points_b):
    """
    计算两组点之间的最短距离，单位 mm
    """
    if len(points_a) == 0 or len(points_b) == 0:
        return np.inf

    tree = cKDTree(points_b)
    dist, _ = tree.query(points_a, k=1)
    return float(dist.min())


def make_shortened_planting_mask(mask, affine, target_length):
    """
    缩短种植钉 mask。

    规则：
    - 根据 label 1 拟合主轴；
    - 判断哪一端更靠近 pipe；
    - 保留远离 pipe 的一端；
    - 从靠近 pipe 的一端裁短到 target_length。
    """
    nail_ijk, nail_xyz = get_mask_points(mask, 1, affine)
    pipe_ijk, pipe_xyz = get_mask_points(mask, 2, affine)

    if len(nail_xyz) == 0:
        raise ValueError("没有找到 label 1 planting_nail")

    if len(pipe_xyz) == 0:
        raise ValueError("没有找到 label 2 pipe")

    info = get_planting_nail_info(nail_xyz)

    center = info["center"]
    axis = info["axis"]
    t = (nail_xyz - center) @ axis

    t_min = t.min()
    t_max = t.max()
    current_length = t_max - t_min

    # 如果目标长度比当前还长，不处理
    if target_length >= current_length:
        return mask == 1

    # 判断管道更靠近圆柱哪一端
    end_min = center + axis * t_min
    end_max = center + axis * t_max

    dist_to_min = min_distance_between_points(pipe_xyz, end_min[None, :])
    dist_to_max = min_distance_between_points(pipe_xyz, end_max[None, :])

    # 管道靠近哪端，就裁哪端
    if dist_to_min < dist_to_max:
        # 裁 t_min 这一端，保留 t_max 端
        new_t_min = t_max - target_length
        new_t_max = t_max
    else:
        # 裁 t_max 这一端，保留 t_min 端
        new_t_min = t_min
        new_t_max = t_min + target_length

    keep = (t >= new_t_min) & (t <= new_t_max)

    new_nail_mask = np.zeros(mask.shape, dtype=bool)
    kept_ijk = nail_ijk[keep]
    new_nail_mask[kept_ijk[:, 0], kept_ijk[:, 1], kept_ijk[:, 2]] = True

    return new_nail_mask


def process_one_file(input_path, output_path):
    nii = nib.load(input_path)
    mask = nii.get_fdata().astype(np.uint8)
    affine = nii.affine
    header = nii.header.copy()

    nail_ijk, nail_xyz = get_mask_points(mask, 1, affine)
    pipe_ijk, pipe_xyz = get_mask_points(mask, 2, affine)

    if len(nail_xyz) == 0:
        print(f"{os.path.basename(input_path)} 没有 label 1")
        return

    if len(pipe_xyz) == 0:
        print(f"{os.path.basename(input_path)} 没有 label 2")
        return

    info = get_planting_nail_info(nail_xyz)
    current_height = info["height"]

    print(f"\n{os.path.basename(input_path)}")
    print(f"估计半径: {info['radius']:.2f} mm")
    print(f"估计高度: {current_height:.2f} mm")

    # 找到当前最接近的标准长度
    current_length = min(LENGTH_CANDIDATES, key=lambda x: abs(x - current_height))

    print(f"匹配原始长度: {current_length} mm")

    new_nail_mask = mask == 1
    final_length = current_length

    for target_length in LENGTH_CANDIDATES:
        if target_length > current_length:
            continue

        candidate_nail_mask = make_shortened_planting_mask(mask, affine, target_length)

        candidate_nail_ijk = np.argwhere(candidate_nail_mask)
        candidate_nail_xyz = nib.affines.apply_affine(affine, candidate_nail_ijk)

        dist = min_distance_between_points(candidate_nail_xyz, pipe_xyz)

        print(f"尝试长度 {target_length} mm，距离 pipe: {dist:.2f} mm")

        if dist >= DIST_THRESHOLD:
            new_nail_mask = candidate_nail_mask
            final_length = target_length
            break

    # 生成新 mask
    new_mask = np.zeros(mask.shape, dtype=np.uint8)

    # pipe 保留为 2
    new_mask[mask == 2] = 2

    # new planting nail 为 1
    new_mask[new_nail_mask] = 1

    new_nii = nib.Nifti1Image(new_mask, affine, header)
    nib.save(new_nii, output_path)

    print(f"最终长度: {final_length} mm")
    print(f"保存: {output_path}")


def batch_process(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for file in sorted(os.listdir(input_dir)):
        if not file.endswith(".nii.gz"):
            continue

        input_path = os.path.join(input_dir, file)
        output_path = os.path.join(output_dir, file)

        process_one_file(input_path, output_path)


if __name__ == "__main__":
    input_dir = r"E:\CY\lower_front_tooth_implant\AblationTest\ROI\2_UP\merge\labelsTr"
    output_dir = r"E:\CY\lower_front_tooth_implant\AblationTest\ROI\2_UP\merge\labelsTr_distance_judgment"

    batch_process(input_dir, output_dir)