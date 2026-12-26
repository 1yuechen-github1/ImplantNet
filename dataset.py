# Copyright 2020 - 2022 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import glob
import json
import numpy as np
import torch
from tqdm import tqdm
import SimpleITK as sitk
from monai import transforms, data
from torch.utils.data import Dataset


class ImplantDataset(Dataset):
    def __init__(self, datalist, metadata, transform=None, cache=False) -> None:
        super().__init__()
        self.transform = transform
        self.datalist = datalist
        self.metadata = metadata
        self.cache = cache
        if cache:
            self.cache_data = []
            for i in tqdm(range(len(datalist)), total=len(datalist)):
                d = self.read_data(datalist[i])
                self.cache_data.append(d)

    def read_data(self, data_path):
        
        image_path = data_path[0]
        label_path = data_path[1]
        item_name = os.path.basename(label_path).split(".")[0]

        image_data = sitk.GetArrayFromImage(sitk.ReadImage(image_path))
        image_data = np.expand_dims(image_data, axis=0).astype(np.float32)

        seg_data = sitk.GetArrayFromImage(sitk.ReadImage(label_path))
        seg_data = np.expand_dims(seg_data, axis=0).astype(np.int32)

        return {
            "image": image_data,
            "label": seg_data,
            "info": {
                "name": item_name,
                "class_label": self.metadata[item_name]["class_label"],
                "image_path": image_path,
            }
        } 

    def __getitem__(self, i):
        if self.cache:
            image = self.cache_data[i]
        else :
            image = self.read_data(self.datalist[i])
        image = self.transform(image)
        return image

    def __len__(self):
        return len(self.datalist)


class PtImplantDataset(Dataset):
    """Keep preprocessed cases in RAM; random crops and augmentation stay online."""
    def __init__(self, files, metadata, transform=None):
        self.files = files
        self.metadata = metadata
        self.transform = transform
        self.data = []
        for path in tqdm(files, desc="Loading PT cache"):
            self.data.append(torch.load(path, map_location="cpu", weights_only=False))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        data = self.data[index]
        name = data["name"]
        sample = {
            "image": data["image"].numpy(),
            "label": data["label"].numpy(),
            "info": {"name": name, "class_label": self.metadata[name]["class_label"]},
        }
        return self.transform(sample) if self.transform else sample


def preprocess_to_pt(data_dir, pt_dir):
    """Convert NIfTI image/label pairs to normalized per-case .pt files."""
    os.makedirs(pt_dir, exist_ok=True)
    with open(os.path.join(data_dir, "metadata.json"), encoding="utf-8") as f:
        metadata = json.load(f)
    for split in ("imagesTr", "imagesTs"):
        image_dir = os.path.join(data_dir, split)
        label_dir = os.path.join(data_dir, "labelsTr" if split == "imagesTr" else "labelsTs")
        for image_path in tqdm(sorted(glob.glob(os.path.join(image_dir, "*.nii.gz"))), desc=split):
            name = os.path.basename(image_path).replace("_0000.nii.gz", "")
            label_path = os.path.join(label_dir, f"{name}.nii.gz")
            if not os.path.isfile(label_path):
                raise FileNotFoundError(f"Missing label for {image_path}: {label_path}")
            if name not in metadata:
                raise KeyError(f"{name} missing from metadata.json")
            out_path = os.path.join(pt_dir, f"{name}.pt")
            image = sitk.GetArrayFromImage(sitk.ReadImage(image_path)).astype(np.float32)
            image = np.clip(image / 255.0, 0.0, 1.0)
            label = sitk.GetArrayFromImage(sitk.ReadImage(label_path)).astype(np.float32)
            # This trainer is binary; merge every positive label into foreground.
            label = (label > 0).astype(np.float32)
            # Pad both tensors identically when an ROI is smaller than training crop.
            pad_width = [(0, max(0, 128 - size)) for size in image.shape]
            image = np.pad(image, pad_width, mode="constant", constant_values=0)
            label = np.pad(label, pad_width, mode="constant", constant_values=0)
            torch.save({
                "name": name,
                "image": torch.from_numpy(image[None].copy()),
                "label": torch.from_numpy(label[None].copy()),
            }, out_path)


def get_implant_dataset(data_dir, cache=True, is_train=True, split_json=None):
    with open(f"{data_dir}/metadata.json", 'r') as file:
        metadata = json.load(file)

    if split_json is not None:
        with open(split_json, "r", encoding="utf-8") as file:
            data_split = json.load(file)
        image_by_name = {}
        label_by_name = {}
        for folder in ("imagesTr", "imagesTs"):
            for path in glob.glob(os.path.join(data_dir, folder, "*.nii.gz")):
                name = os.path.basename(path).replace("_0000.nii.gz", "")
                image_by_name[name] = path
        for folder in ("labelsTr", "labelsTs"):
            for path in glob.glob(os.path.join(data_dir, folder, "*.nii.gz")):
                name = os.path.basename(path).replace(".nii.gz", "")
                label_by_name[name] = path

        def files_for(case_names):
            missing = [
                name for name in case_names
                if name not in image_by_name or name not in label_by_name
            ]
            if missing:
                raise FileNotFoundError(
                    f"Missing image/label files for split cases: {missing[:10]}"
                )
            return [[image_by_name[name], label_by_name[name]] for name in case_names]

        train_files = files_for(data_split["train"])
        test_files = files_for(data_split["val"])
    else:
        all_images = sorted(glob.glob(f"{data_dir}/imagesTr/*.nii.gz"))
        all_labels = sorted(glob.glob(f"{data_dir}/labelsTr/*.nii.gz"))
        train_files = [[all_images[i], all_labels[i]] for i in range(len(all_images))]

        all_images = sorted(glob.glob(f"{data_dir}/imagesTs/*.nii.gz"))
        all_labels = sorted(glob.glob(f"{data_dir}/labelsTs/*.nii.gz"))
        test_files = [[all_images[i], all_labels[i]] for i in range(len(all_images))]

    train_transform = transforms.Compose([
        transforms.ScaleIntensityRanged(
            keys=["image"], a_min=0.0, a_max=255.0, b_min=0.0, b_max=1.0, clip=True
        ),
        transforms.RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=(128, 128, 128),
            pos=1,
            neg=1,
            # num_samples=3,
        ),
        # only sagittal flip is enabled because of tooth prior
        transforms.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=0.2),
        transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.2),
        transforms.ToTensord(keys=["image", "label"],),
    ])
    val_transform = transforms.Compose([
        transforms.ScaleIntensityRanged(
            keys=["image"], a_min=0.0, a_max=255.0, b_min=0.0, b_max=1.0, clip=True
        ),
        transforms.CenterSpatialCropd(
            keys=["image", "label"], roi_size=(128, 128, 128)
        ),
        transforms.ToTensord(keys=["image", "label"]),
    ])
    test_transform = transforms.Compose([
        transforms.ScaleIntensityRanged(
            keys=["image"], a_min=0.0, a_max=255.0, b_min=0.0, b_max=1.0, clip=True
        ),
        transforms.CenterSpatialCropd(
            keys=["image", "label"], 
            roi_size=(128, 128, 128)
        ),
        transforms.ToTensord(keys=["image", "label"]),
    ])
    
    if is_train:
        train_ds = ImplantDataset(train_files, metadata, transform=train_transform, cache=cache)
        val_ds = ImplantDataset(test_files, metadata, transform=val_transform, cache=cache)
        return train_ds, val_ds
    else:
        return ImplantDataset(test_files, metadata, transform=test_transform)


def get_implant_dataset_pt(data_dir, pt_dir, is_train=True, split_json=None):
    with open(os.path.join(data_dir, "metadata.json"), encoding="utf-8") as f:
        metadata = json.load(f)
    split_path = split_json or os.path.join(data_dir, "splits_final.json")
    with open(split_path, encoding="utf-8") as f:
        split = json.load(f)
    train_files = sorted(glob.glob(os.path.join(pt_dir, "*.pt")))
    train_names = set(split["train"])
    val_names = set(split["val"])
    train_files = [p for p in train_files if os.path.basename(p)[:-3] in train_names]
    test_files = [p for p in sorted(glob.glob(os.path.join(pt_dir, "*.pt")))
                  if os.path.basename(p)[:-3] in val_names]
    train_transform = transforms.Compose([
        transforms.RandCropByPosNegLabeld(keys=["image", "label"], label_key="label",
                                          spatial_size=(128, 128, 128), pos=1, neg=1),
        transforms.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=0.2),
        transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.2),
        transforms.ToTensord(keys=["image", "label"]),
    ])
    val_transform = transforms.Compose([
        transforms.CenterSpatialCropd(
            keys=["image", "label"], roi_size=(128, 128, 128)
        ),
        transforms.ToTensord(keys=["image", "label"]),
    ])
    if is_train:
        return (PtImplantDataset(train_files, metadata, train_transform),
                PtImplantDataset(test_files, metadata, val_transform))
    test_transform = transforms.Compose([
        transforms.CenterSpatialCropd(keys=["image", "label"], roi_size=(128, 128, 128)),
        transforms.ToTensord(keys=["image", "label"]),
    ])
    return PtImplantDataset(test_files, metadata, test_transform)


def get_region_dataset(data_dir, cache=True, is_train=True):
    
    with open(f"{data_dir}/splits_final.json", 'r') as file:
        data_split = json.load(file)
    with open(f"{data_dir}/metadata.json", 'r') as file:
        metadata = json.load(file)

    all_images = sorted(glob.glob(f"{data_dir}/imagesTr/*.nii.gz"))
    all_labels =  sorted(glob.glob(f"{data_dir}/labelsTr/*.nii.gz"))
    train_files = [[all_images[i], all_labels[i]] for i in range(len(all_images))]

    all_images = sorted(glob.glob(f"{data_dir}/imagesTs/*.nii.gz"))
    all_labels =  sorted(glob.glob(f"{data_dir}/labelsTs/*.nii.gz"))
    test_files = [[all_images[i], all_labels[i]] for i in range(len(all_images))]

    train_transform = transforms.Compose([
        transforms.ScaleIntensityRanged(
            keys=["image"], a_min=0.0, a_max=255.0, b_min=0.0, b_max=1.0, clip=True
        ),
        transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=0.2),
        transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.2),
        transforms.ToTensord(keys=["image", "label"],),
    ])
    test_transform = transforms.Compose([
        transforms.ScaleIntensityRanged(
            keys=["image"], a_min=0.0, a_max=255.0, b_min=0.0, b_max=1.0, clip=True
        ),
        transforms.ToTensord(keys=["image", "label"]),
    ])

    if is_train:
        train_ds = ImplantDataset(train_files, transform=train_transform, cache=cache)
        val_ds = ImplantDataset(test_files, transform=test_transform, cache=cache)
        return train_ds, val_ds
    else:
        return ImplantDataset(test_files, transform=test_transform)
