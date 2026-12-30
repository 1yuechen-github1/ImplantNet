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
import re
import glob
import json
import numpy as np
import torch
from tqdm import tqdm
import SimpleITK as sitk
from monai import transforms
from torch.utils.data import Dataset


def _strip_nii(name):
    return name[:-len(".nii.gz")] if name.endswith(".nii.gz") else name


def _channel_paths(image_dir, name):
    """Return the channel files of one case in channel order.

    Channels are named ``<name>_0000.nii.gz``, ``<name>_0001.nii.gz``, ...
    and must be numbered contiguously from 0000. A legacy unsuffixed
    ``<name>.nii.gz`` is accepted as a single-channel case.
    """
    pattern = os.path.join(
        glob.escape(image_dir),
        f"{glob.escape(name)}_[0-9][0-9][0-9][0-9].nii.gz",
    )
    channel_re = re.compile(rf"^{re.escape(name)}_(\d{{4}})\.nii\.gz$")
    indexed = {}
    for path in glob.glob(pattern):
        match = channel_re.match(os.path.basename(path))
        if match is not None:
            indexed[int(match.group(1))] = path

    if indexed:
        found = sorted(indexed)
        expected = list(range(len(found)))
        if found != expected:
            raise ValueError(
                f"{name}: channel indices must be contiguous from 0000; "
                f"found {found}"
            )
        return [indexed[i] for i in found]

    legacy = os.path.join(image_dir, f"{name}.nii.gz")
    if os.path.isfile(legacy):
        return [legacy]
    raise FileNotFoundError(
        f"No input channels for case {name!r} in {image_dir}; "
        f"expected {name}_0000.nii.gz"
    )


def _collect_cases(data_dir, split_img, split_lbl):
    """List cases as ``[[channel_paths...], label_path]`` anchored on labels."""
    image_dir = os.path.join(data_dir, split_img)
    label_dir = os.path.join(data_dir, split_lbl)
    cases = []
    for label_path in sorted(
        glob.glob(os.path.join(glob.escape(label_dir), "*.nii.gz"))
    ):
        name = _strip_nii(os.path.basename(label_path))
        cases.append([_channel_paths(image_dir, name), label_path])
    return cases


def _check_channel_consistency(cases, split_label=""):
    """Ensure every case in a split has the same number of input channels."""
    counts = {}
    for image_paths, _ in cases:
        counts.setdefault(len(image_paths), []).append(
            os.path.basename(image_paths[0])
        )
    if len(counts) > 1:
        detail = "; ".join(
            f"{count} channels: {', '.join(names[:3])}"
            + (" ..." if len(names) > 3 else "")
            for count, names in sorted(counts.items())
        )
        prefix = f"{split_label}: " if split_label else ""
        raise ValueError(f"{prefix}cases have inconsistent channel counts -> {detail}")
    return next(iter(counts), 0)


def _label_index(data_dir):
    index = {}
    for folder in ("labelsTr", "labelsTs"):
        pattern = os.path.join(glob.escape(os.path.join(data_dir, folder)), "*.nii.gz")
        for path in glob.glob(pattern):
            index[_strip_nii(os.path.basename(path))] = path
    return index


def _cases_from_names(data_dir, names, label_index):
    cases = []
    missing = []
    folder_map = {"labelsTr": "imagesTr", "labelsTs": "imagesTs"}
    for name in names:
        label_path = label_index.get(name)
        if label_path is None:
            missing.append(f"{name} (label)")
            continue
        image_folder = folder_map.get(os.path.basename(os.path.dirname(label_path)))
        if image_folder is None:
            missing.append(f"{name} (unknown label folder)")
            continue
        try:
            paths = _channel_paths(os.path.join(data_dir, image_folder), name)
        except FileNotFoundError:
            missing.append(f"{name} (images)")
            continue
        cases.append([paths, label_path])
    if missing:
        raise FileNotFoundError(
            f"Missing image/label files for split cases: {missing[:10]}"
        )
    return cases


class ImplantDataset(Dataset):
    def __init__(self, datalist, metadata=None, transform=None, cache=False) -> None:
        super().__init__()
        self.transform = transform
        self.datalist = datalist
        self.metadata = metadata
        self.cache = cache
        self.num_channels = _check_channel_consistency(datalist)
        if cache:
            self.cache_data = []
            for i in tqdm(range(len(datalist)), total=len(datalist)):
                self.cache_data.append(self.read_data(datalist[i]))

    def read_data(self, data_path):
        # data_path 为 [通道文件路径列表, label 路径]，通道数任意
        image_paths, label_path = data_path
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        if not image_paths:
            raise ValueError(f"Case {label_path}: no input channel files")

        item_name = _strip_nii(os.path.basename(label_path))

        channels = []
        shape = None
        for path in image_paths:
            img = sitk.GetArrayFromImage(sitk.ReadImage(path)).astype(np.float32)
            # 归一化（NIfTI 原始范围 0~255），逐通道使用相同规则
            img = np.clip(img / 255.0, 0.0, 1.0)
            if shape is None:
                shape = img.shape
            elif img.shape != shape:
                raise ValueError(
                    f"{item_name}: channel shapes differ, {os.path.basename(path)} "
                    f"is {img.shape}, expected {shape}"
                )
            channels.append(img)
        image_data = np.stack(channels, axis=0)  # (C, H, W, D)

        seg_data = sitk.GetArrayFromImage(sitk.ReadImage(label_path))
        seg_data = (seg_data > 0).astype(np.float32)
        seg_data = np.expand_dims(seg_data, axis=0)  # (1, H, W, D)

        return {
            "image": image_data,
            "label": seg_data,
            "info": {
                "name": item_name,
                "class_label": (
                    self.metadata[item_name]["class_label"]
                    if self.metadata and item_name in self.metadata
                    else None
                ),
                "image_path": image_paths[0],
            },
        }

    def __getitem__(self, i):
        if self.cache:
            image = self.cache_data[i]
        else:
            image = self.read_data(self.datalist[i])
        return self.transform(image) if self.transform else image

    def __len__(self):
        return len(self.datalist)


class PtImplantDataset(Dataset):
    """Keep preprocessed cases in RAM; random crops and augmentation stay online."""

    def __init__(self, files, metadata=None, transform=None):
        self.files = files
        self.metadata = metadata
        self.transform = transform
        self.data = []
        self.num_channels = None
        for path in tqdm(files, desc="Loading PT cache"):
            data = torch.load(path, map_location="cpu", weights_only=False)
            channels = int(data["image"].shape[0])
            if self.num_channels is None:
                self.num_channels = channels
            elif channels != self.num_channels:
                raise ValueError(
                    f"{os.path.basename(path)}: {channels} channels, "
                    f"but other cases have {self.num_channels}"
                )
            self.data.append(data)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        data = self.data[index]
        name = data["name"]
        sample = {
            "image": data["image"].numpy(),
            "label": data["label"].numpy(),
            # "info": {
            #     "name": name,
            #     "class_label": (
            #         self.metadata[name]["class_label"]
            #         if self.metadata and name in self.metadata
            #         else None
            #     ),
            # },
        }
        return self.transform(sample) if self.transform else sample


def preprocess_to_pt(data_dir, pt_dir):
    """Convert NIfTI cases of any channel count to normalized per-case .pt files."""
    os.makedirs(pt_dir, exist_ok=True)
    for split, label_split in (("imagesTr", "labelsTr"), ("imagesTs", "labelsTs")):
        cases = _collect_cases(data_dir, split, label_split)
        num_channels = _check_channel_consistency(cases, split)
        print(f"{split}: {len(cases)} cases, {num_channels} channel(s) per case")

        for image_paths, label_path in tqdm(cases, desc=split):
            name = _strip_nii(os.path.basename(label_path))
            out_path = os.path.join(pt_dir, f"{name}.pt")

            chans = []
            for p in image_paths:
                img = sitk.GetArrayFromImage(sitk.ReadImage(p)).astype(np.float32)
                img = np.clip(img / 255.0, 0.0, 1.0)
                chans.append(img)
            image = np.stack(chans, axis=0)  # (C, H, W, D)

            label = sitk.GetArrayFromImage(sitk.ReadImage(label_path)).astype(np.float32)
            # This trainer is binary; merge every positive label into foreground.
            label = (label > 0).astype(np.float32)

            # Pad image and label identically along the spatial dimensions.
            pad_width = [(0, 0)] + [
                (0, max(0, 128 - size)) for size in image.shape[1:]
            ]
            image = np.pad(image, pad_width, mode="constant", constant_values=0)
            label = np.pad(label, pad_width[1:], mode="constant", constant_values=0)

            torch.save(
                {
                    "name": name,
                    "image": torch.from_numpy(image.copy()),        # (C, H, W, D)
                    "label": torch.from_numpy(label[None].copy()),  # (1, H, W, D)
                    "num_channels": num_channels,
                },
                out_path,
            )


def get_implant_dataset(data_dir, cache=True, is_train=True, split_json=None):
    with open(f"{data_dir}/metadata.json", "r") as file:
        metadata = json.load(file)

    if split_json is not None:
        with open(split_json, "r", encoding="utf-8") as file:
            data_split = json.load(file)
        label_index = _label_index(data_dir)
        train_files = _cases_from_names(data_dir, data_split["train"], label_index)
        test_files = _cases_from_names(data_dir, data_split["val"], label_index)
    else:
        train_files = _collect_cases(data_dir, "imagesTr", "labelsTr")
        test_files = _collect_cases(data_dir, "imagesTs", "labelsTs")

    _check_channel_consistency(train_files, "train")
    _check_channel_consistency(test_files, "val")

    train_transform = transforms.Compose([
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
        transforms.CenterSpatialCropd(
            keys=["image", "label"], roi_size=(128, 128, 128)
        ),
        transforms.ToTensord(keys=["image", "label"]),
    ])
    test_transform = transforms.Compose([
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
    # with open(os.path.join(data_dir, "metadata.json"), encoding="utf-8") as f:
    #     metadata = json.load(f)
    split_path = split_json or os.path.join(data_dir, "splits_final.json")
    with open(split_path, encoding="utf-8") as f:
        split = json.load(f)
    all_files = sorted(glob.glob(os.path.join(pt_dir, "*.pt")))
    train_names = set(split["train"])
    val_names = set(split["val"])
    train_files = [p for p in all_files if os.path.basename(p)[:-3] in train_names]
    test_files = [p for p in all_files if os.path.basename(p)[:-3] in val_names]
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
    metadata = None
    if is_train:
        train_ds = PtImplantDataset(train_files, metadata, train_transform)
        val_ds = PtImplantDataset(test_files, metadata, val_transform)
        if train_ds.num_channels != val_ds.num_channels:
            raise ValueError(
                f"train has {train_ds.num_channels} channels, "
                f"val has {val_ds.num_channels}"
            )
        return train_ds, val_ds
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

    train_files = _collect_cases(data_dir, "imagesTr", "labelsTr")
    test_files = _collect_cases(data_dir, "imagesTs", "labelsTs")

    train_transform = transforms.Compose([
        transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=0.2),
        transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.2),
        transforms.ToTensord(keys=["image", "label"],),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensord(keys=["image", "label"]),
    ])

    if is_train:
        train_ds = ImplantDataset(train_files, metadata, transform=train_transform, cache=cache)
        val_ds = ImplantDataset(test_files, metadata, transform=test_transform, cache=cache)
        return train_ds, val_ds
    else:
        return ImplantDataset(test_files, metadata, transform=test_transform)
