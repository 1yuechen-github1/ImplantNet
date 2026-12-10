import os
import argparse
import csv
import json
import numpy as np
import pydicom
import SimpleITK as sitk
from scipy import ndimage
from skimage.transform import rescale
from data_utils import *


def get_args_parser():
    parser = argparse.ArgumentParser('', add_help=False)
    parser.add_argument('--data_path', type=str, default='./../ImplantData/3_UF') # 1_LP 2_UP 3_UF
    parser.add_argument('--spacing', type=float, default=0.3)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--min_component_voxels', type=int, default=10)
    parser.add_argument('--results_path', type=str, default='results/ImplantGeneration_UNet_3_UF')

    return parser


def main(args) :
    predict_path = [item.path for item in os.scandir(f"{args.results_path}/predict") if item.is_file()]
    predict_path.sort()
    
    os.makedirs(os.path.join(args.results_path, "standard_implant"), exist_ok=True)
    
    for it in range(len(predict_path)) :
        data_name = os.path.basename(predict_path[it])

        predict_img = sitk.ReadImage(predict_path[it])
        predict = sitk.GetArrayFromImage(predict_img)
        foreground = predict > args.threshold

        # 26-neighbour connected components; each plausible component is one implant.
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

        standard_array = np.zeros(predict.shape, dtype=np.uint8)
        radius_vox = 3.3 / (2.0 * args.spacing)
        grid = np.indices(predict.shape, dtype=np.float32).reshape(3, -1).T
        for component_id in candidates:
            points = np.argwhere(components == component_id).astype(np.float32)
            center_of_mass = points.mean(axis=0)
            _, _, vh = np.linalg.svd(points - center_of_mass, full_matrices=False)
            direction = vh[0]
            projection = (points - center_of_mass) @ direction
            low, high = projection.min(), projection.max()
            center = center_of_mass + direction * ((low + high) / 2.0)
            length_vox = max(float(high - low) + 1.0, 1.0)

            relative = grid - center
            axial = relative @ direction
            radial_sq = np.sum(relative * relative, axis=1) - axial * axial
            cylinder = ((np.abs(axial) <= length_vox / 2.0)
                        & (radial_sq <= radius_vox ** 2))
            standard_array |= cylinder.reshape(predict.shape).astype(np.uint8)

        standard_img = sitk.GetImageFromArray(standard_array)
        standard_img.CopyInformation(predict_img)
        sitk.WriteImage(standard_img, os.path.join(args.results_path, "standard_implant", data_name))

        print(f"{data_name}: {component_count} components found, "
              f"{len(candidates)} implant(s) retained, diameter=3.3 mm")


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Make standard cylinder from segmentation results', parents=[get_args_parser()])
    args = parser.parse_args()

    main(args)
