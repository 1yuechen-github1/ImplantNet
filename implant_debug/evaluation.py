import os
import csv
import numpy as np
import SimpleITK as sitk
from medpy.metric.binary import dc, jc, hd95, asd
import surface_distance as surdist
from data_utils import *
from tabulate import tabulate


def get_segmentation_metrics(label, predict, spacing=0.3):
    # calculate segmentation loss of cylinder
    dice = dc(predict, label)
    HD95 = hd95(predict, label, 0.3)
    ASD = asd(predict, label, 0.3)
    IOU = jc(predict, label)
    predict = predict.astype(bool)
    label = label.astype(bool)
    surdistance = surdist.compute_surface_distances(label, predict, spacing_mm=(0.3, 0.3, 0.3))
    suriou = np.average(surdist.compute_surface_overlap_at_tolerance(surdistance, 1))
    surdice = surdist.compute_surface_dice_at_tolerance(surdistance, 1)
    return dice, HD95, ASD, IOU, surdistance, suriou, surdice


def get_spatial_metrics(label, predict):
    # compute cylinder parameters for predict and groundtruth
    center_p, direction_p, radius_p, length_p = get_cylinder_param(predict)
    center_g, direction_g, radius_g, length_g = get_cylinder_param(label)
    
    # get centers of the top and bottom faces
    upper_center_p = center_p + length_p * direction_p * 0.5 / 0.3
    bottom_center_p = center_p - length_p * direction_p * 0.5 / 0.3
    upper_center_g = center_g + length_g * direction_g * 0.5 / 0.3
    bottom_center_g = center_g - length_g * direction_g * 0.5 / 0.3
    
    # calculate spacial loss of cylinder
    diameter = radius_p * 2 - radius_g * 2
    length = length_p - length_g
    inplant_position = np.linalg.norm(upper_center_p - upper_center_g) * 0.3
    endpoint_position = np.linalg.norm(bottom_center_p - bottom_center_g) * 0.3
    angle = np.arccos(np.dot(direction_g, direction_p)) * 180 / np.pi
    implant_lateral1 = (upper_center_p[1] - upper_center_g[1]) * 0.3
    implant_lateral2 = (upper_center_p[2] - upper_center_g[2]) * 0.3
    endpoint_lateral1 = (bottom_center_p[1] - bottom_center_g[1]) * 0.3
    endpoint_lateral2 = (bottom_center_p[2] - bottom_center_g[2]) * 0.3
    implant_depth = (upper_center_p[0] - upper_center_g[0]) * 0.3
    endpoint_depth = (bottom_center_p[0] - bottom_center_g[0]) * 0.3

    return diameter, length, inplant_position, endpoint_position, angle, implant_depth, endpoint_depth, radius_p, length_p, radius_g, length_g


if __name__ == '__main__':
    
    # get predict and groundtruth
    label_path = 'ImplantData/datasets/ImplantGeneration/2_UP/labelsTs'
    predict_path = 'results/ImplantGeneration_UNet_2_UP/predict'
    label_dirs = [item.path for item in os.scandir(label_path) if item.is_file()]
    predict_dirs = [item.path for item in os.scandir(predict_path) if item.is_file()]
    label_dirs.sort()
    predict_dirs.sort()

    # Prepare CSV file
    table_data = []
    headers = [
        "Name", "Dice", "HD95", "ASD", "IOU", "SurIOU", "SurDice",
        "LengthPre", "LengthGT", "DiameterPre", "DiameterGT", 
        "DiameterLoss", "LengthLoss", "ImpPos", "EndPos", "Angle", "ImpDep", "EndDep"
    ]
    csv_file = os.path.join(os.path.dirname(predict_path), 'evaluation_metrics.csv')
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Write header
        writer.writerow(headers)
    
    for it in range(len(label_dirs)) :
        data_name = os.path.split(label_dirs[it])[-1].split('.')[0]
        
        # get files
        label = sitk.ReadImage(label_dirs[it])
        label = sitk.GetArrayFromImage(label)
        predict = sitk.ReadImage(predict_dirs[it])
        predict = sitk.GetArrayFromImage(predict)

        Dice, HD95, ASD, IOU, surdistance, suriou, surdice = get_segmentation_metrics(label, predict)
        diameter, length, inplant_position, endpoint_position, angle, implant_depth, endpoint_depth, radius_p, length_p, radius_g, length_g = get_spatial_metrics(label, predict)
        
        # Format metrics to 4 decimal places
        metrics = [
            f"{Dice:.4f}", f"{HD95:.4f}", f"{ASD:.4f}", f"{IOU:.4f}", 
            f"{suriou:.4f}", f"{surdice:.4f}",
            f"{length_p:.4f}", f"{length_g:.4f}", f"{radius_p*2:.4f}", f"{radius_g*2:.4f}", 
            f"{diameter:.4f}", f"{length:.4f}", f"{inplant_position:.4f}", 
            f"{endpoint_position:.4f}", f"{angle:.4f}",
            f"{implant_depth:.4f}", f"{endpoint_depth:.4f}"
        ]
        
        # Add to table data
        table_data.append([data_name] + metrics)
        
        # Write to CSV
        with open(csv_file, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([data_name] + metrics)
    
    print(tabulate(table_data, headers=headers, tablefmt="grid", floatfmt=".4f"))
