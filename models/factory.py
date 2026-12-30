"""训练和推理共用模型入口；所有模型均返回原始 logits。"""

MODEL_NAMES = ("unet", "segresnet", "unetr", "vnet", "unet3d", "resunet3d")


def build_model(name, in_channels=1):
    in_channels = int(in_channels)
    if in_channels < 1:
        raise ValueError(f"in_channels must be >= 1, got {in_channels}")
    # 按需导入，避免加载未选模型的依赖。
    if name == "unet":
        from model import UNet
        return UNet(in_channels=in_channels)
    if name == "segresnet":
        from models.SegResNet import SegResNet
        return SegResNet(in_channels=in_channels)
    if name == "unetr":
        from models.UNETR import UNETR
        return UNETR(in_channels=in_channels)
    if name == "vnet":
        from models.VNet import VNet
        return VNet(in_channels=in_channels)
    if name == "unet3d":
        from models.UNet3D import UNet3D
        return UNet3D(in_channels=in_channels)
    if name == "resunet3d":
        from models.ResidualUNet3D import ResidualUNet3D
        return ResidualUNet3D(in_channels=in_channels)
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
