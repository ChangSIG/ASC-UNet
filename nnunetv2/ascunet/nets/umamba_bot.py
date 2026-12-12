"""
U-Mamba Bot, nnU-Net integration.

Ma, J., Li, F., Wang, B. (2024). U-Mamba: Enhancing Long-range Dependency for Biomedical Image Segmentation.
arXiv:2401.04722

Network:
- encoder: dynamic_network_architectures ResidualEncoder. ResEnc stem (one conv-norm-nonlin, no stride), then one
  StackedResidualBlocks (ResNet-D BasicBlockD) per resolution stage, downsampling with the strided first conv of each
  stage. The number of residual blocks per stage follows nnU-Net's self-configuration (the plans' n_conv_per_stage,
  2 per stage for KiTS23), as described in the paper
- bottleneck: one MambaLayer applied to the output of the last encoder stage, skips[-1] = mamba_layer(skips[-1]).
  (B, C, Z, Y, X) is flattened to (B, N, C) (N = Z * Y * X, last axis fastest), LayerNorm(C),
  Mamba(d_model=C, d_state=16, d_conv=4, expand=2), reshaped back to (B, C, Z, Y, X). As in the paper there is no
  residual connection around the Mamba layer. LayerNorm + Mamba run in fp32 with autocast disabled
- decoder: dynamic_network_architectures UNetResDecoder (transposed conv, concat with the skip,
  StackedResidualBlocks with the plans' n_conv_per_stage_decoder blocks, 1x1 seg head per stage), deep supervision
- init: InitWeights_He(1e-2) on all convs, then the last norm of every BasicBlockD (encoder and decoder) is
  zero-initialised (as in nnU-Net's ResidualUNet). Mamba and LayerNorm keep their own initialisation
- 58.4 M parameters with the KiTS23 3d_fullres plans

Differences to the official U-Mamba Bot:
- written for nnU-Net 2.6 (the official code targets 2.1.1): build_network_architecture is a staticmethod with the
  2.6 signature and torch.compile is disabled in the trainer
- Mamba comes from the official mamba_ssm (Mamba-1, mamba_simple.Mamba, CUDA kernels) through
  nnunetv2.ascunet.mamba_utils.get_mamba_cls. d_state / d_conv / expand = 16 / 4 / 2 (mamba_ssm defaults)
- trained with the shared protocol of nnUNetTrainerBench (region Dice + BCE, 500 epochs, no TTA)

Note: nnU-Net's SGD applies its weight decay (3e-5) to all parameters, including Mamba's A_log and D.
"""
import pydoc
from typing import Union, Type, List, Tuple

import torch
from dynamic_network_architectures.architectures.abstract_arch import AbstractDynamicNetworkArchitectures
from dynamic_network_architectures.building_blocks.helper import convert_conv_op_to_dim
from dynamic_network_architectures.building_blocks.residual import BasicBlockD, BottleneckD
from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder
from dynamic_network_architectures.building_blocks.unet_residual_decoder import UNetResDecoder
from dynamic_network_architectures.initialization.weight_init import InitWeights_He, init_last_bn_before_add_to_0
from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd

from nnunetv2.ascunet.mamba_utils import get_mamba_cls
from nnunetv2.utilities.helpers import dummy_context

# residual blocks per encoder stage, same preset as nnU-Net's ResEncUNetPlanner (UNet_blocks_per_stage_encoder)


class MambaLayer(nn.Module):
    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        """
        Mamba over all voxels of a feature map: (B, C, *spatial) -> (B, N, C) -> LayerNorm -> Mamba -> (B, C, *spatial)
        The output replaces the input (no residual connection), as in U-Mamba.
        """
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = get_mamba_cls()(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x):
        b, c = x.shape[:2]
        assert c == self.dim, f"expected {self.dim} channels, got {c}"
        img_dims = x.shape[2:]
        # as in U-Mamba, LayerNorm + Mamba run in fp32 even inside nnU-Net's fp16 autocast. The output stays fp32;
        # the next op (transposed conv) is cast by autocast again.
        # (devices without autocast support, e.g. 'meta' for shape checks, get a dummy context)
        with torch.autocast(x.device.type, enabled=False) if torch.amp.is_autocast_available(x.device.type) \
                else dummy_context():
            x_flat = x.float().reshape(b, c, -1).transpose(1, 2)  # (b, n, c), tokens in C order (last axis fastest)
            out = self.mamba(self.norm(x_flat))
        return out.transpose(1, 2).reshape(b, c, *img_dims)


class UMambaBot(AbstractDynamicNetworkArchitectures):
    def __init__(self,
                 input_channels: int,
                 n_stages: int,
                 features_per_stage: Union[int, List[int], Tuple[int, ...]],
                 conv_op: Type[_ConvNd],
                 kernel_sizes: Union[int, List[int], Tuple[int, ...]],
                 strides: Union[int, List[int], Tuple[int, ...]],
                 n_blocks_per_stage: Union[int, List[int], Tuple[int, ...]],
                 num_classes: int,
                 n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
                 conv_bias: bool = False,
                 norm_op: Union[None, Type[nn.Module]] = None,
                 norm_op_kwargs: dict = None,
                 dropout_op: Union[None, Type[_DropoutNd]] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Union[None, Type[torch.nn.Module]] = None,
                 nonlin_kwargs: dict = None,
                 deep_supervision: bool = False,
                 block: Union[Type[BasicBlockD], Type[BottleneckD]] = BasicBlockD,
                 bottleneck_channels: Union[int, List[int], Tuple[int, ...]] = None,
                 stem_channels: int = None,
                 d_state: int = 16,
                 d_conv: int = 4,
                 expand: int = 2
                 ):
        """
        Same arguments as dynamic_network_architectures' ResidualUNet (residual encoder + residual decoder) plus the
        Mamba hyperparameters of the bottleneck layer.
        """
        super().__init__()

        self.key_to_encoder = "encoder.stages"
        self.key_to_stem = "encoder.stem"
        self.keys_to_in_proj = ("encoder.stem.convs.0.conv", "encoder.stem.convs.0.all_modules.0")

        if isinstance(n_blocks_per_stage, int):
            n_blocks_per_stage = [n_blocks_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)
        assert len(n_blocks_per_stage) == n_stages, "n_blocks_per_stage must have as many entries as we have " \
                                                    f"resolution stages. here: {n_stages}. " \
                                                    f"n_blocks_per_stage: {n_blocks_per_stage}"
        assert len(n_conv_per_stage_decoder) == (n_stages - 1), "n_conv_per_stage_decoder must have one less entries " \
                                                                f"as we have resolution stages. here: {n_stages} " \
                                                                f"stages, so it should have {n_stages - 1} entries. " \
                                                                f"n_conv_per_stage_decoder: {n_conv_per_stage_decoder}"
        self.encoder = ResidualEncoder(input_channels, n_stages, features_per_stage, conv_op, kernel_sizes, strides,
                                       n_blocks_per_stage, conv_bias, norm_op, norm_op_kwargs, dropout_op,
                                       dropout_op_kwargs, nonlin, nonlin_kwargs, block, bottleneck_channels,
                                       return_skips=True, disable_default_stem=False, stem_channels=stem_channels)
        self.mamba_layer = MambaLayer(self.encoder.output_channels[-1], d_state=d_state, d_conv=d_conv, expand=expand)
        self.decoder = UNetResDecoder(self.encoder, num_classes, n_conv_per_stage_decoder, deep_supervision)

    def forward(self, x):
        skips = self.encoder(x)
        # only the bottleneck goes through Mamba. It feeds the first transposed conv of the decoder (skips[-1] is not
        # used as a skip connection)
        skips[-1] = self.mamba_layer(skips[-1])
        return self.decoder(skips)

    def compute_conv_feature_map_size(self, input_size):
        # the Mamba layer is not counted (as for every non-conv op in nnU-Net's VRAM estimate)
        assert len(input_size) == convert_conv_op_to_dim(self.encoder.conv_op), \
            "just give the image size without color/feature channels or batch channel. Do not give " \
            "input_size=(b, c, x, y(, z)). Give input_size=(x, y(, z))!"
        return self.encoder.compute_conv_feature_map_size(input_size) + \
            self.decoder.compute_conv_feature_map_size(input_size)

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)
        init_last_bn_before_add_to_0(module)


def get_umamba_bot_from_plans(arch_init_kwargs: dict,
                              arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                              num_input_channels: int,
                              num_output_channels: int,
                              deep_supervision: bool = True,
                              allow_init: bool = True,
                              n_blocks_per_stage: Union[None, int, List[int], Tuple[int, ...]] = None) -> UMambaBot:
    """
    Builds U-Mamba Bot from the arch_kwargs of a nnU-Net UNet configuration (PlainConvUNet or ResidualEncoderUNet
    plans): stages, features, kernels, strides, norm, nonlin, dropout and n_conv_per_stage_decoder are taken from the
    plans. Residual blocks per encoder stage: n_blocks_per_stage if given, else the plans' n_blocks_per_stage
    (ResidualEncoderUNet plans) or n_conv_per_stage (PlainConvUNet plans).
    Does not modify arch_init_kwargs (it is the plans dict of the configuration manager).
    """
    required = ('n_stages', 'features_per_stage', 'conv_op', 'kernel_sizes', 'strides', 'n_conv_per_stage_decoder')
    missing = [k for k in required if k not in arch_init_kwargs.keys()]
    if len(missing) > 0:
        raise RuntimeError(f"arch_init_kwargs lack {missing}. U-Mamba Bot can only be built from the plans of a nnU-Net "
                           f"UNet configuration.")
    architecture_kwargs = dict(**arch_init_kwargs)
    for ri in arch_init_kwargs_req_import:
        if architecture_kwargs[ri] is not None:
            architecture_kwargs[ri] = pydoc.locate(architecture_kwargs[ri])

    n_stages = architecture_kwargs['n_stages']
    if n_blocks_per_stage is None:
        n_blocks_per_stage = architecture_kwargs.get('n_blocks_per_stage', architecture_kwargs.get('n_conv_per_stage'))

    network = UMambaBot(
        input_channels=num_input_channels,
        n_stages=n_stages,
        features_per_stage=architecture_kwargs['features_per_stage'],
        conv_op=architecture_kwargs['conv_op'],
        kernel_sizes=architecture_kwargs['kernel_sizes'],
        strides=architecture_kwargs['strides'],
        n_blocks_per_stage=n_blocks_per_stage,
        num_classes=num_output_channels,
        n_conv_per_stage_decoder=architecture_kwargs['n_conv_per_stage_decoder'],
        conv_bias=architecture_kwargs.get('conv_bias', False),
        norm_op=architecture_kwargs.get('norm_op'),
        norm_op_kwargs=architecture_kwargs.get('norm_op_kwargs'),
        dropout_op=architecture_kwargs.get('dropout_op'),
        dropout_op_kwargs=architecture_kwargs.get('dropout_op_kwargs'),
        nonlin=architecture_kwargs.get('nonlin'),
        nonlin_kwargs=architecture_kwargs.get('nonlin_kwargs'),
        deep_supervision=deep_supervision,
    )
    if allow_init:
        network.apply(network.initialize)
    return network
