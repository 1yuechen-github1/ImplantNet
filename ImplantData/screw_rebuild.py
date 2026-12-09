import argparse
from collections import deque
import os

import numpy as np
import SimpleITK as sitk


STANDARD_IMPLANT_LENGTHS_MM = (8.0, 10.0, 12.0, 14.0)


def load_label_array(label_path):
    """Read a label image and return both the image and array."""
    label_image = sitk.ReadImage(label_path)
    label_array = sitk.GetArrayFromImage(label_image)
    return label_image, label_array


def get_connected_components(mask):
    """Split a 3D binary mask into 6-neighborhood connected components."""
    visited = np.zeros(mask.shape, dtype=bool)
    components = []
    directions = (
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    )

    foreground_points = np.argwhere(mask)
    for seed in foreground_points:
        seed_tuple = tuple(seed)
        if visited[seed_tuple]:
            continue

        queue = deque([seed_tuple])
        visited[seed_tuple] = True
        component = []

        while queue:
            z, y, x = queue.popleft()
            component.append((z, y, x))
            for dz, dy, dx in directions:
                nz, ny, nx = z + dz, y + dy, x + dx
                if nz < 0 or ny < 0 or nx < 0:
                    continue
                if nz >= mask.shape[0] or ny >= mask.shape[1] or nx >= mask.shape[2]:
                    continue
                if visited[nz, ny, nx] or not mask[nz, ny, nx]:
                    continue
                visited[nz, ny, nx] = True
                queue.append((nz, ny, nx))

        components.append(np.array(component, dtype=np.int32))

    return components


def fit_component_axis(component_points_phys):
    """Estimate the principal axis of one connected component in physical space."""
    center = component_points_phys.mean(axis=0)
    centered_points = component_points_phys - center

    if len(component_points_phys) == 1:
        direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        _, _, vh = np.linalg.svd(centered_points, full_matrices=False)
        direction = vh[0]

    direction = direction / (np.linalg.norm(direction) + 1e-8)
    projections = centered_points @ direction
    min_proj = projections.min()
    max_proj = projections.max()
    lower_center = center + min_proj * direction
    upper_center = center + max_proj * direction

    if upper_center[0] > lower_center[0]:
        upper_center, lower_center = lower_center, upper_center
        direction = -direction

    return center, upper_center, lower_center, direction


def select_length_by_component_volume(component_points, spacing_zyx, radius_mm, candidate_lengths_mm=None):
    """Match one component to the closest standard implant length by volume."""
    if candidate_lengths_mm is None:
        candidate_lengths_mm = STANDARD_IMPLANT_LENGTHS_MM

    voxel_volume_mm3 = float(np.prod(spacing_zyx))
    component_volume_mm3 = float(len(component_points) * voxel_volume_mm3)
    candidate_volumes_mm3 = {
        float(length_mm): float(np.pi * (radius_mm ** 2) * length_mm)
        for length_mm in candidate_lengths_mm
    }
    matched_length_mm = min(
        candidate_volumes_mm3,
        key=lambda length_mm: abs(candidate_volumes_mm3[length_mm] - component_volume_mm3),
    )
    return matched_length_mm, component_volume_mm3, candidate_volumes_mm3


def get_screw_dic(label_array, spacing_zyx, radius_mm=3.3, candidate_lengths_mm=None):
    """Build screw parameters from connected components in the label."""
    mask = label_array > 0
    components = get_connected_components(mask)
    screw_dic = {}

    for comp_id, component_points in enumerate(components):
        component_points_phys = component_points.astype(np.float32) * spacing_zyx
        center, _, _, direction = fit_component_axis(component_points_phys)
        matched_length_mm, component_volume_mm3, candidate_volumes_mm3 = select_length_by_component_volume(
            component_points=component_points,
            spacing_zyx=spacing_zyx,
            radius_mm=radius_mm,
            candidate_lengths_mm=candidate_lengths_mm,
        )

        half_length = matched_length_mm / 2.0
        upper_center = center - direction * half_length
        lower_center = center + direction * half_length

        screw_dic[comp_id] = {
            "center": center,
            "upper_center": upper_center,
            "lower_center": lower_center,
            "radius": float(radius_mm),
            "length": float(matched_length_mm),
            "direction": direction.astype(np.float32),
            "component_volume_mm3": float(component_volume_mm3),
            "candidate_volumes_mm3": candidate_volumes_mm3,
        }

    return screw_dic


def render_cylinder_mask(volume_shape, spacing_zyx, screw_dic):
    """Render cylinders from screw_dic into a binary mask."""
    zz, yy, xx = np.mgrid[
        0:volume_shape[0],
        0:volume_shape[1],
        0:volume_shape[2],
    ]
    voxel_points = np.stack((zz, yy, xx), axis=-1).astype(np.float32)
    physical_points = voxel_points * spacing_zyx.reshape((1, 1, 1, 3))

    rebuilt_mask = np.zeros(volume_shape, dtype=np.uint8)

    for screw_cfg in screw_dic.values():
        center = screw_cfg["center"].astype(np.float32)
        direction = screw_cfg["direction"].astype(np.float32)
        direction = direction / (np.linalg.norm(direction) + 1e-8)
        radius = float(screw_cfg["radius"])
        half_length = float(screw_cfg["length"]) / 2.0

        relative_vectors = physical_points - center
        projection = np.sum(relative_vectors * direction, axis=-1)
        perpendicular = relative_vectors - projection[..., None] * direction
        perpendicular_dist_sq = np.sum(perpendicular * perpendicular, axis=-1)

        cylinder_mask = (np.abs(projection) <= half_length) & (perpendicular_dist_sq <= radius * radius)
        rebuilt_mask[cylinder_mask] = 1

    return rebuilt_mask


def save_mask_as_nii(mask_array, reference_image, output_path):
    """Save mask and keep spatial metadata from the reference image."""
    output_image = sitk.GetImageFromArray(mask_array.astype(np.uint8))
    output_image.CopyInformation(reference_image)
    sitk.WriteImage(output_image, output_path)


def resample_label_to_spacing(label_image, target_spacing_zyx):
    """Resample the label to the target spacing when needed."""
    original_spacing_xyz = np.array(label_image.GetSpacing(), dtype=np.float32)
    target_spacing_xyz = np.array(target_spacing_zyx[::-1], dtype=np.float32)

    if np.allclose(original_spacing_xyz, target_spacing_xyz, atol=1e-6):
        return label_image

    original_size = np.array(label_image.GetSize(), dtype=np.int32)
    new_size = np.round(original_size * original_spacing_xyz / target_spacing_xyz).astype(np.int32)
    new_size = np.maximum(new_size, 1)

    resampler = sitk.ResampleImageFilter()
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetOutputSpacing(tuple(target_spacing_xyz.tolist()))
    resampler.SetSize([int(v) for v in new_size.tolist()])
    resampler.SetOutputOrigin(label_image.GetOrigin())
    resampler.SetOutputDirection(label_image.GetDirection())
    resampler.SetDefaultPixelValue(0)

    return resampler.Execute(label_image)


def rebuild_screw_mask(label_path, output_path, radius_mm=3.3, candidate_lengths_mm=None, target_spacing=0.3,args=None):
    """Complete pipeline: read label, resample if needed, estimate screws, rebuild mask."""
    label_image, _ = load_label_array(label_path)
    image_spacing_zyx = np.array(label_image.GetSpacing()[::-1], dtype=np.float32)

    if np.isscalar(target_spacing):
        target_spacing_zyx = np.array([target_spacing, target_spacing, target_spacing], dtype=np.float32)
    else:
        target_spacing_zyx = np.array(target_spacing, dtype=np.float32)

    if not np.allclose(image_spacing_zyx, target_spacing_zyx, atol=1e-6):
        print("Original spacing (zyx):", image_spacing_zyx)
        print("Target spacing (zyx):", target_spacing_zyx)
        label_image = resample_label_to_spacing(label_image, target_spacing_zyx)

    label_array = sitk.GetArrayFromImage(label_image)
    spacing_zyx = np.array(label_image.GetSpacing()[::-1], dtype=np.float32)
    print("Working spacing (zyx):", spacing_zyx)

    screw_dic = get_screw_dic(
        label_array,
        spacing_zyx,
        radius_mm=radius_mm,
        candidate_lengths_mm=candidate_lengths_mm,
    )
    
    # for screw_cfg in screw_dic.values(): # 长度/spacing后单位是体素
    #     screw_cfg['length'] = screw_cfg['length'] / args.spacing
    rebuilt_mask = render_cylinder_mask(label_array.shape, spacing_zyx, screw_dic)
    save_mask_as_nii(rebuilt_mask, label_image, output_path)
    return screw_dic, rebuilt_mask


def is_nii_file(file_name):
    """Return True when the file is a .nii or .nii.gz file."""
    return file_name.endswith(".nii") or file_name.endswith(".nii.gz")


def build_output_path(input_path, output_path):
    """Build the final output path from input and output arguments."""
    base_name = os.path.basename(input_path)
    if base_name.endswith(".nii.gz"):
        stem = base_name[:-7]
    else:
        stem = os.path.splitext(base_name)[0]

    if os.path.isdir(output_path) or not is_nii_file(output_path):
        os.makedirs(output_path, exist_ok=True)
        return os.path.join(output_path, f"{stem}.nii.gz")

    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    return output_path


def collect_input_paths(label_path):
    """Support either a single input file or a directory of files."""
    if os.path.isfile(label_path):
        return [label_path]

    if os.path.isdir(label_path):
        input_paths = []
        for file_name in sorted(os.listdir(label_path)):
            file_path = os.path.join(label_path, file_name)
            if os.path.isfile(file_path) and is_nii_file(file_name):
                input_paths.append(file_path)
        return input_paths

    raise FileNotFoundError(f"Input path not found: {label_path}")


def get_args_parser():
    parser = argparse.ArgumentParser(description="Rebuild implant labels as regular cylinders.")
    parser.add_argument("--label_path", type=str, required=True, help="Input .nii/.nii.gz file or a directory containing them.")
    parser.add_argument("--output_path", type=str, default="", help="Output .nii.gz path or output directory.")
    parser.add_argument("--radius", type=float, default=1.65, help="Cylinder radius in mm.")
    parser.add_argument(
        "--length_candidates",
        type=float,
        nargs="+",
        default=list(STANDARD_IMPLANT_LENGTHS_MM),
        help="Candidate implant lengths in mm. Default: 8 10 12 14.",
    )
    parser.add_argument(
        "--spacing",
        type=float,
        default=0.3,
        help="Target voxel spacing in mm. The label is resampled first when needed.",
    )
    return parser


def main():
    parser = get_args_parser()
    args = parser.parse_args()

    input_paths = collect_input_paths(args.label_path)
    if not input_paths:
        raise FileNotFoundError(f"No nii files found in: {args.label_path}")

    for label_path in input_paths:
        output_path = build_output_path(label_path, args.output_path)
        screw_dic, rebuilt_mask = rebuild_screw_mask(
            label_path=label_path,
            output_path=output_path,
            radius_mm=args.radius,
            candidate_lengths_mm=args.length_candidates,
            target_spacing=args.spacing,
            args=args,
        )

        print(f"Processing: {label_path}")
        print(f"Detected components: {len(screw_dic)}")
        for comp_id, screw_cfg in screw_dic.items():
            print(f"Component {comp_id}:")
            print(f"  center: {screw_cfg['center']}")
            print(f"  upper_center: {screw_cfg['upper_center']}")
            print(f"  lower_center: {screw_cfg['lower_center']}")
            print(f"  direction: {screw_cfg['direction']}")
            print(f"  radius(mm): {screw_cfg['radius']}")
            print(f"  length(mm): {screw_cfg['length']}")
            print(f"  component_volume(mm^3): {screw_cfg['component_volume_mm3']}")
            print(f"  candidate_volumes(mm^3): {screw_cfg['candidate_volumes_mm3']}")
        print(f"Rebuilt voxels: {int(rebuilt_mask.sum())}")
        print(f"Saved rebuilt mask to: {output_path}")


if __name__ == "__main__":
    main()
