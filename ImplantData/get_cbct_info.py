import pydicom
import os

data_dic ={}
cbct_dir = r'Z:\1.CY-SPACE\下前牙种植模拟\下前牙种植模拟\251-400总院森田'
for root, dirs, files in os.walk(cbct_dir):
    for file in files:
        if file.endswith('SLZ000.dcm') or file.endswith('SLZ+000.dcm') or file.endswith('11000.dcm') or file.endswith('SLZ_000.dcm'):
            
            dcm_path = os.path.join(root, file)
            file_name = os.path.basename(os.path.dirname(dcm_path))[:3]
            dcm = pydicom.dcmread(dcm_path, force=True)
            window_center = dcm.get("WindowCenter")
            window_width = dcm.get("WindowWidth")
            rescale_slope = dcm.get("RescaleSlope")
            rescale_intercept = dcm.get("RescaleIntercept")
            PixelSpacing = dcm.get("PixelSpacing")
            slice_thickness = dcm.get("SliceThickness")
            spacing = f"{PixelSpacing[0]},{PixelSpacing[1]},{slice_thickness}"
            print(spacing)
            dir_filename = os.path.basename(os.path.dirname(os.path.dirname(dcm_path)))
            if len(dir_filename) > 7:
                num = 2
            else:
                num = 1
            data_dic[file_name] = {
                "WindowCenter": window_center,
                "WindowWidth": window_width,
                "RescaleSlope": rescale_slope,
                "spacing": spacing,
                "implant_num": num
            }

import pandas as pd
pd.DataFrame(data_dic).T.to_csv(f'{cbct_dir}\\cbct_info.csv', index=True)
# print(len(data_list))