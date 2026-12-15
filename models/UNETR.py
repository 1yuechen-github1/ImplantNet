"""基于 MONAI 的三维 UNETR，默认适配当前数据集的 128³ 输入。"""
import inspect

from monai.networks.nets import UNETR as _UNETR


class UNETR(_UNETR):
    def __init__(self, in_channels=1, out_channels=1, img_size=(128, 128, 128),
                 feature_size=16, hidden_size=768, mlp_dim=3072,
                 num_heads=12, dropout_rate=0.0):
        # 新版 MONAI 不再需要 img_size；旧版用它创建位置编码。
        options = dict(in_channels=in_channels, out_channels=out_channels,
                       feature_size=feature_size, hidden_size=hidden_size,
                       mlp_dim=mlp_dim, num_heads=num_heads,
                       dropout_rate=dropout_rate, spatial_dims=3,
                       norm_name="instance", res_block=True)
        if "img_size" in inspect.signature(_UNETR.__init__).parameters:
            options["img_size"] = img_size
        super().__init__(**options)
