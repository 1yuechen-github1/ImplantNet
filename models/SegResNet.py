"""Standard MONAI SegResNet for 3D implant segmentation.

Returns raw logits; the training loss applies sigmoid.
"""
from monai.networks.nets import SegResNet as _SegResNet


class SegResNet(_SegResNet):
    def __init__(self, spatial_dims=3, in_channels=1, out_channels=1,
                 init_filters=16, blocks_down=(1, 2, 2, 4),
                 blocks_up=(1, 1, 1), dropout_prob=None):
        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            init_filters=init_filters,
            blocks_down=blocks_down,
            blocks_up=blocks_up,
            dropout_prob=dropout_prob,
        )
