import os
from tqdm import tqdm
import math
import numpy as np
import SimpleITK as sitk
from monai.losses.dice import DiceLoss

import torch
import torch.nn as nn 
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


class Engine:
    def __init__(
        self,
        model: nn.Module,
        max_epochs: int = 50,
        batch_size: int = 2,
        val_every: int = 5,
        results_dir: str = "./results",
        lr: float = 2e-4,
        weight_decay: float = 1e-3,
        num_workers: int = 4,
        amp: bool = False,
        pin_memory: bool = True,
    ):
        super().__init__()

        # Core setup
        self.max_epochs = int(max_epochs)
        self.val_every = int(val_every)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp = bool(amp) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        
        # Model
        self.model = model
        self.model.to(self.device)
        self.loss = DiceLoss(sigmoid=True)
        # 对照相比较 DiceLoss 有没有提升
        # self.dice_loss = DiceLoss(sigmoid=True)
        # self.bce_loss = nn.BCEWithLogitsLoss()
        self.optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        # I/O
        self.log_dir = os.path.join(results_dir, "log")
        os.makedirs(self.log_dir, exist_ok=True)
        self.weight_dir = os.path.join(results_dir, "weight")
        os.makedirs(self.weight_dir, exist_ok=True)
        self.predict_dir = os.path.join(results_dir, "predict")
        os.makedirs(self.predict_dir, exist_ok=True)
        
        # Tracking
        self.best_dice = 0.0
        self.global_step = 0
    
    
    def train(self, train_dataset, val_dataset):
        self.tb = SummaryWriter(self.log_dir)
        
        loader_options = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory and self.device.type == "cuda",
        }
        if self.num_workers > 0:
            loader_options["persistent_workers"] = True
            loader_options["prefetch_factor"] = 2
        train_loader = DataLoader(train_dataset, shuffle=True, batch_size=self.batch_size,
                                  drop_last=True, **loader_options)
        val_loader = DataLoader(val_dataset, shuffle=False, batch_size=1,
                                drop_last=False, **loader_options)
        
        self.scheduler = self._build_scheduler(steps_per_epoch=len(train_loader))
        
        start_epoch = getattr(self, "start_epoch", 0)
        for epoch in range(start_epoch, self.max_epochs):
            train_loss = self.train_one_epoch(train_loader, epoch)
            if self.tb is not None:
                self.tb.add_scalar("loss/train", train_loss, epoch)
                self.tb.add_scalar("lr", self.optimizer.param_groups[0]["lr"], epoch)
            
            if (epoch + 1) % self.val_every == 0 :
                val_loss, val_dice = self.validate(val_loader, epoch)
                if self.tb is not None:
                    self.tb.add_scalar("loss/val", val_loss, epoch)
                    self.tb.add_scalar("dice/val", val_dice, epoch)

                if val_dice > self.best_dice:
                    self.best_dice = val_dice
                    self.save_checkpoint(os.path.join(self.weight_dir, "best.pt"), epoch + 1)
            
                self.save_checkpoint(os.path.join(self.weight_dir, "last.pt"), epoch + 1)
        
        if self.tb is not None:
            self.tb.close()


    def train_one_epoch(self, data_loader, epoch: int):
        self.model.train()
        running_loss = 0.0
        
        pbar = tqdm(data_loader, leave=True)
        for step, batch in enumerate(pbar):
            images, labels, infos = self._extract_batch_tensors(
                batch if isinstance(batch, dict) else batch[0])
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True).float()
            
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
                outputs = self.model(images)
                loss = self.loss(outputs.float(), labels)
                # loss = 0.8 * self.dice_loss(outputs.float(), labels.float()) + 0.2 * self.bce_loss(outputs.float(), labels.float())


            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.optimizer.zero_grad()

            running_loss += loss.detach().item()
            self.global_step += 1

            pbar.set_description(f"[train e{epoch}] loss={running_loss/(step+1):.4f}")

        return running_loss / max(1, (step + 1))


    @torch.no_grad()
    def validate(self, data_loader, epoch: int):
        self.model.eval()

        running_loss = 0.0
        running_dice = 0.0
        n_batches = 0

        pbar = tqdm(data_loader, leave=True)
        for step, batch in enumerate(pbar):
            images, labels, infos = self._extract_batch_tensors(
                batch if isinstance(batch, dict) else batch[0])
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True).float()

            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
                outputs = self.model(images)
                loss = self.loss(outputs.float(), labels)
                # loss = 0.8 * self.dice_loss(outputs.float(), labels.float()) + 0.2 * self.bce_loss(outputs.float(), labels.float())
            dice = self._dice_coefficient(outputs, labels)

            running_loss += loss.detach().item()
            running_dice += dice.detach().item()
            n_batches += 1

            pbar.set_description(
                f"[valid e{epoch}] loss={running_loss/n_batches:.4f} dice={running_dice/n_batches:.4f}"
            )

        mean_loss = running_loss / len(data_loader)
        mean_dice = running_dice / len(data_loader)

        return mean_loss, mean_dice


    @torch.no_grad()
    def inference(self, test_dataset):

        test_loader = DataLoader(test_dataset, shuffle=False, batch_size=1, num_workers=self.num_workers,
                                 drop_last=False, pin_memory=self.pin_memory and self.device.type == "cuda")
        self.model.eval()

        dice_all = 0.0

        for step, batch in enumerate(test_loader):
            images, labels, infos = self._extract_batch_tensors(batch)
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True).float()

            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
                preds = self.model(images)
            dice = self._dice_coefficient(preds, labels)

            dice_all += dice.detach().item()

            save_output = (torch.sigmoid(preds) > 0.5).cpu().numpy()[0][0]
            image_path = infos.get("image_path", [None])[0]
            if image_path and os.path.isfile(image_path):
                reference = sitk.ReadImage(image_path)
                source_size = tuple(reference.GetSize())
                prediction_size = tuple(reversed(save_output.shape))
                if prediction_size == source_size:
                    restored_output = save_output.astype(np.uint8)
                else:
                    restored_output = np.zeros(
                        tuple(reversed(source_size)), dtype=np.uint8
                    )
                    source_shape = restored_output.shape
                    prediction_shape = save_output.shape
                    starts = [
                        (source_shape[axis] - prediction_shape[axis]) // 2
                        for axis in range(3)
                    ]
                    ends = [starts[axis] + prediction_shape[axis] for axis in range(3)]
                    if any(start < 0 for start in starts):
                        raise RuntimeError(
                            f"{infos['name'][0]}: prediction size {prediction_size} "
                            f"is larger than source image size {source_size}"
                        )
                    restored_output[
                        starts[0]:ends[0], starts[1]:ends[1], starts[2]:ends[2]
                    ] = save_output.astype(np.uint8)
                save_output = sitk.GetImageFromArray(restored_output)
                save_output.CopyInformation(reference)
            else:
                save_output = sitk.GetImageFromArray(save_output.astype(np.uint8))
            sitk.WriteImage(save_output, f"{self.predict_dir}/{infos['name'][0]}.nii.gz")

            # Export the exact tensors used by the metric in the same local grid.
            # Comparing the cropped prediction with the original ROI is invalid.
            audit_dir = os.path.join(self.predict_dir, "metric_inputs")
            os.makedirs(audit_dir, exist_ok=True)
            name = infos['name'][0]
            gt_array = (labels[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
            gt_image = sitk.GetImageFromArray(gt_array)
            image_image = sitk.GetImageFromArray(images[0, 0].float().cpu().numpy())
            sitk.WriteImage(gt_image, os.path.join(audit_dir, f"{name}_gt.nii.gz"))
            sitk.WriteImage(image_image, os.path.join(audit_dir, f"{name}_image.nii.gz"))
            saved_pred = sitk.GetArrayFromImage(sitk.ReadImage(
                os.path.join(self.predict_dir, f"{name}.nii.gz"))) > 0
            saved_gt = sitk.GetArrayFromImage(sitk.ReadImage(
                os.path.join(audit_dir, f"{name}_gt.nii.gz"))) > 0
            file_dice = (2 * np.count_nonzero(saved_pred & saved_gt) + 1e-6) / (
                np.count_nonzero(saved_pred) + np.count_nonzero(saved_gt) + 1e-6)
            if not np.isclose(file_dice, dice.item(), atol=1e-5):
                raise RuntimeError(f"{name}: exported Dice {file_dice} != tensor Dice {dice.item()}")

            print(f"[test {name}] dice={dice:.4f} file_dice={file_dice:.4f}")

        mean_dice = dice_all / len(test_loader)

        print(f"Average dice={mean_dice:.4f}")


    @staticmethod
    def _dice_coefficient(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Binary Dice computed on thresholded predictions."""
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        targets = (targets > 0.5).float()

        # flatten per-batch
        preds = preds.view(preds.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (preds * targets).sum(dim=1)
        union = preds.sum(dim=1) + targets.sum(dim=1)
        dice = (2.0 * intersection + eps) / (union + eps)
        return dice.mean()


    def _extract_batch_tensors(self, batch):
        if isinstance(batch, list) and isinstance(batch[0], dict):
            images = torch.stack([item["image"] for item in batch])
            labels = torch.stack([item["label"] for item in batch])
            infos = [item["info"] for item in batch]
        elif isinstance(batch, dict):
            images = batch["image"]
            labels = batch["label"]
            infos = batch["info"]
        elif isinstance(batch, (list, tuple)):
            images, labels, infos = batch
        else:
            raise TypeError(f"Unsupported batch type: {type(batch)}")
        return images, labels, infos


    def _build_scheduler(self, steps_per_epoch: int):
        """Cosine schedule with linear warmup over first 10% epochs."""
        warmup_epochs = max(1, self.max_epochs // 10)
        total_steps = self.max_epochs * steps_per_epoch
        warmup_steps = warmup_epochs * steps_per_epoch

        def lr_lambda(step: int):
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            # cosine from warmup to total
            progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return LambdaLR(self.optimizer, lr_lambda=lr_lambda)
    

    def save_checkpoint(self, weight_path: str, next_epoch: int):
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": next_epoch,
            "best_dice": self.best_dice,
            "global_step": self.global_step,
        }, weight_path)

    def save_model_weights(self, weight_path: str):
        """Save model-only weights for compatibility with inference scripts."""
        torch.save(self.model.state_dict(), weight_path)


    def load_state_dict(self, weight_path: str, strict: bool = True):
        sd = torch.load(weight_path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "model" in sd:
            self.model.load_state_dict(sd["model"], strict=strict)
            if "optimizer" in sd:
                self.optimizer.load_state_dict(sd["optimizer"])
            if "scheduler" in sd and hasattr(self, "scheduler"):
                self.scheduler.load_state_dict(sd["scheduler"])
            if "scaler" in sd:
                self.scaler.load_state_dict(sd["scaler"])
            self.start_epoch = int(sd.get("epoch", 0))
            self.best_dice = float(sd.get("best_dice", self.best_dice))
            self.global_step = int(sd.get("global_step", 0))
            print(f"Resumed full training state from epoch {self.start_epoch}")
        else:
            self.model.load_state_dict(sd, strict=strict)
            self.start_epoch = 0
            print("Loaded model weights only; optimizer and epoch start fresh")

