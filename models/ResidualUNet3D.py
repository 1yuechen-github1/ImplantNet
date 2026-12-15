"""带残差卷积单元的三维 U-Net，输出未经 sigmoid 的 logits。"""
from monai.networks.nets import UNet


class ResidualUNet3D(UNet):
    def __init__(self, in_channels=1, out_channels=1,
                 channels=(32, 64, 128, 256, 512),
                 strides=(2, 2, 2, 2), num_res_units=2, dropout=0.0):
        super().__init__(spatial_dims=3, in_channels=in_channels,
                         out_channels=out_channels, channels=channels,
                         strides=strides, num_res_units=num_res_units,
                         norm="INSTANCE", dropout=dropout)
