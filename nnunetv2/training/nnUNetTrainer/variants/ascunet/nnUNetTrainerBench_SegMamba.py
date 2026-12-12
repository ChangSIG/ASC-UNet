from typing import List, Tuple, Union

import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.ascunet.nnUNetTrainerBench import nnUNetTrainerBench


class nnUNetTrainerBench_SegMamba(nnUNetTrainerBench):
    """
    SegMamba baseline (Xing et al., MICCAI 2024), network in nnunetv2/ascunet/nets/segmamba.py.

    Shared protocol of nnUNetTrainerBench (500 epochs, nnU-Net augmentation, region Dice + BCE, nnU-Net SGD with
    poly LR). SegMamba has a fixed architecture: the network described in the plans is
    ignored except for the number of input / output channels. No deep supervision, no torch.compile.
    The patch size (128^3 for 3d_fullres) must be divisible by 16.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.enable_deep_supervision = False
        assert all(i % 16 == 0 for i in self.configuration_manager.patch_size), \
            f"SegMamba needs a patch size divisible by 16, got {self.configuration_manager.patch_size}"

    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        # imported here so that nnU-Net's trainer discovery never depends on the network code
        from nnunetv2.ascunet.nets.segmamba import SegMamba
        # the plans' architecture (architecture_class_name, arch_init_kwargs) does not apply to SegMamba, and SegMamba
        # has no deep supervision outputs, so enable_deep_supervision is ignored as well
        return SegMamba(in_chans=num_input_channels, out_chans=num_output_channels)

    def set_deep_supervision_enabled(self, enabled: bool):
        # SegMamba always returns a single full resolution output
        pass

    def _do_i_compile(self):
        # Mamba (custom CUDA kernels) is not compiled
        return False
