"""三维 V-Net：残差编码器和解码器，输出未经 sigmoid 的 logits。"""
from monai.networks.nets import VNet as _VNet


class VNet(_VNet):
    def __init__(self, in_channels=1, out_channels=1, dropout_prob=0.5):
        super().__init__(spatial_dims=3, in_channels=in_channels,
                         out_channels=out_channels,
                         dropout_prob_down=dropout_prob,
                         dropout_prob_up=(dropout_prob, dropout_prob))
