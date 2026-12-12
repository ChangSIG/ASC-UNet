from typing import Union, Tuple, List

from torch import nn

from nnunetv2.ascunet.nets.umamba_bot import get_umamba_bot_from_plans
from nnunetv2.training.nnUNetTrainer.variants.ascunet.nnUNetTrainerBench import nnUNetTrainerBench


class nnUNetTrainerBench_UMambaBot(nnUNetTrainerBench):
    """
    U-Mamba Bot baseline (Ma et al. 2024, arXiv 2401.04722), see nnunetv2/ascunet/nets/umamba_bot.py.

    Topology (stages, features, kernels, strides, norm, nonlin, decoder depth) and the number of residual blocks per
    encoder stage come from the 3d_fullres plans; the bottleneck goes through one fp32 Mamba layer.
    Everything else is the shared protocol of nnUNetTrainerBench: deep supervision, nnU-Net SGD (lr 1e-2, momentum
    0.99, nesterov, weight decay 3e-5), PolyLR over 500 epochs, no TTA at validation.
    """

    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        # architecture_class_name (PlainConvUNet in the default plans) is ignored, only its arch kwargs are used
        return get_umamba_bot_from_plans(arch_init_kwargs, arch_init_kwargs_req_import, num_input_channels,
                                         num_output_channels, deep_supervision=enable_deep_supervision,
                                         n_blocks_per_stage=arch_init_kwargs['n_conv_per_stage'])

    def _do_i_compile(self):
        # Mamba (custom CUDA kernels) does not go through torch.compile
        return False

    def initialize(self):
        super().initialize()
        # make it visible in the log whether the CUDA kernels or the pure PyTorch fallback is used
        mod = self.network.module if self.is_ddp else self.network
        mamba = mod.mamba_layer.mamba
        self.print_to_log_file(f"U-Mamba Bot: Mamba implementation {mamba.__class__.__module__}."
                               f"{mamba.__class__.__name__}, residual blocks per encoder stage "
                               f"{[len(s.blocks) for s in mod.encoder.stages]}")
