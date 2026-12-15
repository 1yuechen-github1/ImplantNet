"""三维 U-Net：双卷积、多尺度跳跃连接和转置卷积上采样。"""
from monai.networks.nets import BasicUNet


class UNet3D(BasicUNet):
    def __init__(self, in_channels=1, out_channels=1,
                 features=(32, 32, 64, 128, 256, 32), dropout=0.0):
        super().__init__(spatial_dims=3, in_channels=in_channels,
                         out_channels=out_channels, features=features,
                         dropout=dropout)
