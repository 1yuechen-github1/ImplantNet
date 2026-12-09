from matplotlib.image import resample
import SimpleITK as sitk
import os
import argparse
import gc
def get_args_parser():
    parser = argparse.ArgumentParser('', add_help=False)
    parser.add_argument('--data_path', type=str, default=r'lower_front_tooth_implant/ImplantData/dcm_nii0721')  # 1_LP 2_UP 3_UF
    parser.add_argument('--task', type=str, default='2_UP')
    parser.add_argument('--patch_size', type=int, default=128)
    parser.add_argument('--displacement', type=int, default=16)
    parser.add_argument('--results_path', type=str, default=r'E:\CY\lower_front_tooth_implant\AblationTest\ROI')
    return parser


def extract_patch(image, center, patch_size, displacement=16):
    """
    用 SimpleITK 裁剪 patch，自动 padding
    center: (z, y, x)
    """
    half_patch = patch_size // 2 
    size = [patch_size]*3
    index = [0, 0, 0]
    pad_lower = [0, 0, 0]
    pad_upper = [0, 0, 0]

    
    # 计算裁剪起始点，可能超出图像边界
    for i in range(3):
        index[i] = center[i] - half_patch 
        if index[i] < 0:
            pad_lower[i] = -index[i]
            index[i] = 0
        end = index[i] + size[i]
        if end > image.GetSize()[i]:
            pad_upper[i] = end - image.GetSize()[i]
    index[2] = index[2] + int(displacement * 1.5)
    
    # 裁剪 ROI
    roi_filter = sitk.RegionOfInterestImageFilter()
    roi_filter.SetSize(size)
    roi_filter.SetIndex(index)
    patch = roi_filter.Execute(image)
    
    # padding
    if any(pad_lower) or any(pad_upper):
        pad_filter = sitk.ConstantPadImageFilter()
        pad_filter.SetPadLowerBound(pad_lower)
        pad_filter.SetPadUpperBound(pad_upper)
        pad_filter.SetConstant(0)
        patch = pad_filter.Execute(patch)
    
    return patch


def make_dataset(args):
    images_data_path = [item.path for item in os.scandir(f"{args.data_path}\\imagesTr\\linshi") if item.is_file()]
    # 舍管的mask
    labels_data_path = [item.path for item in os.scandir(f"{args.data_path}\\pipe\\linshi") if item.is_file()]
    # 种植体的mask
    roi_labels_data_path = [item.path for item in os.scandir(f"{args.data_path}\\only_implant\\linshi") if item.is_file()]
    images_data_path.sort()
    labels_data_path.sort()
    # assert len(images_data_path) == len(labels_data_path) and len(images_data_path) == len(roi_labels_data_path), "data number not aligned!"
    
    args.results_path = os.path.join(args.results_path, args.task)
    os.makedirs(os.path.join(args.results_path, "phase1_data","imagesTr"), exist_ok=True)
    os.makedirs(os.path.join(args.results_path, "phase1_data","labelsTr"), exist_ok=True)
    os.makedirs(os.path.join(args.results_path, "unet_data","imagesTr"), exist_ok=True)
    os.makedirs(os.path.join(args.results_path, "unet_data","labelsTr"), exist_ok=True)

    for imges, label, roi_label in zip(images_data_path, labels_data_path, roi_labels_data_path):
        print(f"Processing: {imges}")
        print(f"Processing: {label}")
        print(f"Processing: {roi_label}")
        
        # 读取图像
        # image_data = sitk.ReadImage(imges)
        # label_data = sitk.ReadImage(label) 
        # roi_label_data = sitk.ReadImage(roi_label)

        # label_data = sitk.ReadImage(label)

        # resampler = sitk.ResampleImageFilter()
        # resampler.SetSize(image_data.GetSize())                 
        # resampler.SetOutputSpacing(image_data.GetSpacing())     
        # resampler.SetOutputOrigin(image_data.GetOrigin())       
        # resampler.SetOutputDirection(image_data.GetDirection()) 
        # resampler.SetInterpolator(sitk.sitkNearestNeighbor)   
        # resampler.SetDefaultPixelValue(0)                     

        # roi_label_data = resampler.Execute(roi_label_data)

        # mask_data = sitk.Cast(label_data, sitk.sitkUInt8) > 0
        # roi_label_data[mask_data] = 2 #种植体的mask里面是舍管的区域赋值为2

        # 读取 CT、舍管 mask、种植体 mask
        image_data = sitk.ReadImage(imges)
        label_data = sitk.ReadImage(label)
        roi_label_data = sitk.ReadImage(roi_label)

        # 将所有标签重采样到 CT 的物理空间
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(image_data)
        resampler.SetTransform(sitk.Transform())
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)

        # pipe / 舍管 mask → CT 空间
        label_data = resampler.Execute(label_data)

        # implant mask → CT 空间
        roi_label_data = resampler.Execute(roi_label_data)

        # 确保标签类型一致
        label_data = sitk.Cast(label_data, sitk.sitkUInt8)
        roi_label_data = sitk.Cast(roi_label_data, sitk.sitkUInt8)

        # 舍管区域在种植体 mask 中赋值为 2
        mask_data = label_data > 0
        roi_label_data[mask_data] = 2


        
        # 找中心点（前景）
        label_stats = sitk.LabelShapeStatisticsImageFilter()
        label_stats.Execute(label_data)
        if label_stats.GetNumberOfLabels() > 0:
            # 使用第一个 label 的质心
            # center_physical = label_stats.GetCentroid(1)
            label_image = sitk.Cast(label_data > 0, sitk.sitkUInt8)
            label_stats = sitk.LabelShapeStatisticsImageFilter()
            label_stats.Execute(label_image)
            center_physical = label_stats.GetCentroid(1)

            # 转换为 index
            center_index = image_data.TransformPhysicalPointToIndex(center_physical)
        else:
            # 没有前景，直接用中心
            center_index = [s//2 for s in label_data.GetSize()]
        
        print(f"Center index: {center_index}")
        
        # 裁剪 patch
        image_patch = extract_patch(image_data, center_index, args.patch_size, args.displacement)
        label_patch = extract_patch(roi_label_data, center_index, args.patch_size, args.displacement)
        print(image_patch.GetSize(), label_patch.GetSize())
        # 保存
        sitk.WriteImage(image_patch, os.path.join(args.results_path, "phase1_data", "imagesTr", f"{os.path.split(imges)[-1]}"))
        sitk.WriteImage(label_patch, os.path.join(args.results_path, "phase1_data", "labelsTr", f"{os.path.split(label)[-1]}"))

        unet_label = sitk.Image(roi_label_data)

        # 把值为2的地方设为0
        mask_2 = sitk.Equal(unet_label, 2)
        unet_label = sitk.Mask(unet_label, mask_2 == 0)
        sitk.WriteImage(image_patch, os.path.join(args.results_path, "unet_data", "imagesTr", f"{os.path.split(imges)[-1]}"))
        sitk.WriteImage(unet_label, os.path.join(args.results_path, "unet_data", "labelsTr", f"{os.path.split(label)[-1]}"))
        
        gc.collect()

if __name__ == '__main__':
    parser = argparse.ArgumentParser('', parents=[get_args_parser()])
    args = parser.parse_args()
    make_dataset(args)