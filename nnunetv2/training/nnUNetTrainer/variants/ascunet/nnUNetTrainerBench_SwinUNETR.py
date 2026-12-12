import os
from typing import List, Tuple, Union

import torch
from torch import nn

from nnunetv2.ascunet.nets.swinunetr import build_swinunetr, check_swinunetr_input_size
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.variants.ascunet.nnUNetTrainerBench import nnUNetTrainerBench


class nnUNetTrainerBench_SwinUNETR(nnUNetTrainerBench):
    """
    SwinUNETR baseline (MONAI SwinUNETR v1, feature_size 48). Requires monai (pip install monai --no-deps).
    Deviations from the official SwinUNETR setup are listed in nnunetv2/ascunet/nets/swinunetr.py.

    Same protocol as nnUNetTrainerBench except for
    - the network, which has no deep supervision outputs
    - AdamW(lr 1e-4, weight decay 1e-5) with nnU-Net's poly schedule over self.num_epochs
    - torch.compile is opt-in (nnUNet_compile=1), see _do_i_compile

    ASC_SWIN_CHECKPOINT=1 turns on MONAI's gradient checkpointing of the Swin blocks (less GPU memory, slower; same
    parameters and state_dict keys, so it can be switched on or off when resuming).
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 1e-4
        self.weight_decay = 1e-5
        self.enable_deep_supervision = False
        # fail here rather than in the first forward pass
        check_swinunetr_input_size(self.configuration_manager.patch_size)

    def initialize(self):
        super().initialize()
        # checkpoints are only guaranteed to load with the MONAI version they were trained with, so log it
        import monai  # already imported by build_network_architecture
        n_params = sum(p.numel() for p in self.network.parameters())
        self.print_to_log_file(f"MONAI {getattr(monai, '__version__', 'unknown')} SwinUNETR: {n_params / 1e6:.2f} M "
                               f"parameters, gradient checkpointing (ASC_SWIN_CHECKPOINT): "
                               f"{os.environ.get('ASC_SWIN_CHECKPOINT', '0') == '1'}")

    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        # the PlainConvUNet arguments of the plans are not used. SwinUNETR has a single output, so
        # enable_deep_supervision is ignored as well (the trainer always trains without deep supervision)
        return build_swinunetr(num_input_channels, num_output_channels, feature_size=48,
                               use_checkpoint=os.environ.get('ASC_SWIN_CHECKPOINT', '0') == '1')

    def configure_optimizers(self):
        # fused AdamW works with nnU-Net's grad scaler sequence (unscale_ -> clip -> step), see the Primus trainers
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.initial_lr, weight_decay=self.weight_decay,
                                      fused=self.device.type == 'cuda')
        lr_scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, lr_scheduler

    def set_deep_supervision_enabled(self, enabled: bool):
        # MONAI's SwinUNETR has no decoder.deep_supervision
        pass

    def _do_i_compile(self):
        # opt-in only: MONAI's Swin blocks build the shifted window attention masks in Python in every forward pass,
        # torch.compile has not been validated on this network. nnUNet_compile=1 restores nnU-Net's behaviour
        if os.environ.get('nnUNet_compile', '').lower() in ('true', '1', 't'):
            return super()._do_i_compile()
        return False
