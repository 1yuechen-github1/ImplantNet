# -*- coding: utf-8 -*-
"""验证重构后的 danger_distance_judgment 与原版输出完全一致。

对若干合成用例分别运行旧版逻辑（原样复制的函数）和新版模块，
比较：stdout、输出 mask 数组、affine、header 关键字段。
"""
import io
import os
import sys
import tempfile
from contextlib import redirect_stdout

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

PROJECT_DIR = r"Z:\1.CY-SPACE\下前牙种植模拟\lower_front_tooth_implant\ImplantNet\ImplantNet\ImplantNet-main\ImplantData"
sys.path.insert(0, PROJECT_DIR)
import danger_distance_judgment as new_mod

# ==================== 旧版逻辑（原样复制，仅加 old_ 前缀） ====================

LENGTH_CANDIDATES = [14, 12, 10, 8]
DIST_THRESHOLD = 2.0


def old_get_mask_points(mask, label, affine):
    ijk = np.argwhere(mask == label)
    if len(ijk) == 0:
        return ijk, np.empty((0, 3))
    xyz = nib.affines.apply_affine(affine, ijk)
    return ijk, xyz


def old_get_planting_nail_info(planting_xyz):
    center = planting_xyz.mean(axis=0)
    points_centered = planting_xyz - center
    _, _, vh = np.linalg.svd(points_centered, full_matrices=False)
    axis = vh[0]
    axis = axis / np.linalg.norm(axis)
    t = points_centered @ axis
    t_min = t.min()
    t_max = t.max()
    height = t_max - t_min
    projected = np.outer(t, axis)
    radial_vec = points_centered - projected
    radial_dist = np.linalg.norm(radial_vec, axis=1)
    radius = np.percentile(radial_dist, 95)
    return {"center": center, "axis": axis, "radius": radius,
            "height": height, "t_min": t_min, "t_max": t_max}


def old_min_distance_between_points(points_a, points_b):
    if len(points_a) == 0 or len(points_b) == 0:
        return np.inf
    tree = cKDTree(points_b)
    dist, _ = tree.query(points_a, k=1)
    return float(dist.min())


def old_make_shortened_planting_mask(mask, affine, target_length):
    nail_ijk, nail_xyz = old_get_mask_points(mask, 1, affine)
    pipe_ijk, pipe_xyz = old_get_mask_points(mask, 2, affine)

    if len(nail_xyz) == 0:
        raise ValueError("no label 1")
    if len(pipe_xyz) == 0:
        raise ValueError("no label 2")

    info = old_get_planting_nail_info(nail_xyz)
    center = info["center"]
    axis = info["axis"]
    t = (nail_xyz - center) @ axis

    t_min = t.min()
    t_max = t.max()
    current_length = t_max - t_min

    if target_length >= current_length:
        return mask == 1

    end_min = center + axis * t_min
    end_max = center + axis * t_max

    dist_to_min = old_min_distance_between_points(pipe_xyz, end_min[None, :])
    dist_to_max = old_min_distance_between_points(pipe_xyz, end_max[None, :])

    if dist_to_min < dist_to_max:
        new_t_min = t_max - target_length
        new_t_max = t_max
    else:
        new_t_min = t_min
        new_t_max = t_min + target_length

    keep = (t >= new_t_min) & (t <= new_t_max)

    new_nail_mask = np.zeros(mask.shape, dtype=bool)
    kept_ijk = nail_ijk[keep]
    new_nail_mask[kept_ijk[:, 0], kept_ijk[:, 1], kept_ijk[:, 2]] = True
    return new_nail_mask


def old_process_one_file(input_path, output_path):
    nii = nib.load(input_path)
    mask = nii.get_fdata().astype(np.uint8)
    affine = nii.affine
    header = nii.header.copy()

    nail_ijk, nail_xyz = old_get_mask_points(mask, 1, affine)
    pipe_ijk, pipe_xyz = old_get_mask_points(mask, 2, affine)

    if len(nail_xyz) == 0:
        print(f"{os.path.basename(input_path)} 没有 label 1")
        return
    if len(pipe_xyz) == 0:
        print(f"{os.path.basename(input_path)} 没有 label 2")
        return

    info = old_get_planting_nail_info(nail_xyz)
    current_height = info["height"]

    print(f"\n{os.path.basename(input_path)}")
    print(f"估计半径: {info['radius']:.2f} mm")
    print(f"估计高度: {current_height:.2f} mm")

    current_length = min(LENGTH_CANDIDATES, key=lambda x: abs(x - current_height))

    print(f"匹配原始长度: {current_length} mm")

    new_nail_mask = mask == 1
    final_length = current_length

    for target_length in LENGTH_CANDIDATES:
        if target_length > current_length:
            continue

        candidate_nail_mask = old_make_shortened_planting_mask(mask, affine, target_length)

        candidate_nail_ijk = np.argwhere(candidate_nail_mask)
        candidate_nail_xyz = nib.affines.apply_affine(affine, candidate_nail_ijk)

        dist = old_min_distance_between_points(candidate_nail_xyz, pipe_xyz)

        print(f"尝试长度 {target_length} mm，距离 pipe: {dist:.2f} mm")

        if dist >= DIST_THRESHOLD:
            new_nail_mask = candidate_nail_mask
            final_length = target_length
            break

    new_mask = np.zeros(mask.shape, dtype=np.uint8)
    new_mask[mask == 2] = 2
    new_mask[new_nail_mask] = 1

    new_nii = nib.Nifti1Image(new_mask, affine, header)
    nib.save(new_nii, output_path)

    print(f"最终长度: {final_length} mm")
    print(f"保存: {output_path}")


# ==================== 合成用例 ====================

def rot_affine(angle_deg, spacing):
    a = angle_deg * np.pi / 180.0
    rot = np.array([[np.cos(a), -np.sin(a), 0.0],
                    [np.sin(a),  np.cos(a), 0.0],
                    [0.0, 0.0, 1.0]])
    A = np.eye(4)
    A[:3, :3] = rot @ np.diag(spacing)
    A[:3, 3] = [10.0, -5.0, 3.0]
    return A


def build_case(affine, z0, z1, pipe_center, pipe_radius=3.0,
               nail=True, pipe=True, shape=(64, 64, 64)):
    """体素空间里放一个圆柱（label 1）和一个球（label 2）。"""
    mask = np.zeros(shape, dtype=np.uint8)
    xx, yy, zz = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]].astype(np.float64)
    if nail:
        nail_vox = ((xx - 32) ** 2 + (yy - 32) ** 2 <= 4.0 ** 2) & (zz >= z0) & (zz <= z1)
        mask[nail_vox] = 1
    if pipe:
        px, py, pz = pipe_center
        pipe_vox = (xx - px) ** 2 + (yy - py) ** 2 + (zz - pz) ** 2 <= pipe_radius ** 2
        mask[pipe_vox] = 2
    return mask


def run_case(name, mask, affine):
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "case.nii.gz")
        nib.save(nib.Nifti1Image(mask, affine), base)

        out_old = os.path.join(tmp, "old")
        out_new = os.path.join(tmp, "new")
        os.makedirs(out_old)
        os.makedirs(out_new)
        p_old = os.path.join(out_old, "case.nii.gz")
        p_new = os.path.join(out_new, "case.nii.gz")

        buf_old, buf_new = io.StringIO(), io.StringIO()
        with redirect_stdout(buf_old):
            old_process_one_file(base, p_old)
        with redirect_stdout(buf_new):
            new_mod.process_one_file(base, p_new)

        txt_old = buf_old.getvalue().replace(out_old, "<OUT>")
        txt_new = buf_new.getvalue().replace(out_new, "<OUT>")

        results = [("stdout", txt_old == txt_new)]

        if os.path.exists(p_old) or os.path.exists(p_new):
            a, b = nib.load(p_old), nib.load(p_new)
            results.append(("data", np.array_equal(a.get_fdata(), b.get_fdata())))
            results.append(("affine", np.array_equal(a.affine, b.affine)))
            keys = ["dim", "datatype", "bitpix", "srow_x", "srow_y", "srow_z"]
            results.append(("header", all(np.array_equal(a.header[k], b.header[k]) for k in keys)))
        else:
            results.append(("no-output-file",
                            not os.path.exists(p_old) and not os.path.exists(p_new)))

        ok = all(v for _, v in results)
        status = ", ".join(f"{k}={'OK' if v else 'DIFF'}" for k, v in results)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({status})")
        if not ok:
            print("--- old stdout ---")
            print(txt_old)
            print("--- new stdout ---")
            print(txt_new)
        return ok


def main():
    aff1 = rot_affine(0.0, (0.5, 0.5, 1.0))
    aff2 = rot_affine(37.0, (0.5, 0.5, 1.0))
    aff3 = rot_affine(0.0, (0.4, 0.4, 0.8))
    aff4 = rot_affine(-25.0, (0.6, 0.6, 1.2))
    aff5 = np.eye(4)
    cases = [
        ("pipe near top end, trim top",
         build_case(aff1, 20, 55, (32, 32, 57)), aff1),
        ("pipe near bottom end, trim bottom",
         build_case(aff2, 20, 55, (32, 32, 18)), aff2),
        ("short nail, no trim branch",
         build_case(aff3, 40, 46, (32, 32, 49), pipe_radius=2), aff3),
        ("pipe overlaps middle, all candidates fail",
         build_case(aff4, 20, 55, (32, 32, 38), pipe_radius=4), aff4),
        ("no label 2",
         build_case(aff5, 20, 55, (32, 32, 57), pipe=False), aff5),
        ("no label 1",
         build_case(aff5, 20, 55, (32, 32, 57), nail=False), aff5),
    ]

    all_ok = all(run_case(name, mask, aff) for name, mask, aff in cases)
    print("\nRESULT:", "ALL PASS" if all_ok else "FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
