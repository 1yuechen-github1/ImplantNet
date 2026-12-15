"""训练和推理共用模型入口；所有模型均返回原始 logits。"""

MODEL_NAMES = ("unet", "segresnet", "unetr", "vnet", "unet3d", "resunet3d")


def build_model(name):
    # 按需导入，避免加载未选模型的依赖。
    if name == "unet":
        from model import UNet
        return UNet()
    if name == "segresnet":
        from models.SegResNet import SegResNet
        return SegResNet()
    if name == "unetr":
        from models.UNETR import UNETR
        return UNETR()
    if name == "vnet":
        from models.VNet import VNet
        return VNet()
    if name == "unet3d":
        from models.UNet3D import UNet3D
        return UNet3D()
    if name == "resunet3d":
        from models.ResidualUNet3D import ResidualUNet3D
        return ResidualUNet3D()
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
