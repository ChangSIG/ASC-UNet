"""
ASC-UNet trainers.

nnUNetTrainerASCUNet                    full model: context Mamba branch + HSLA
nnUNetTrainerASCUNet_noCtx              without the context branch (standard nnU-Net data pipeline)
nnUNetTrainerASCUNet_noHSLA             without HSLA
nnUNetTrainerASCUNet_CtxConv_noHSLA     CNN only: conv pyramid context branch, no HSLA
nnUNetTrainerASCUNet_CtxConv            context mixer: global conv pyramid instead of Mamba
nnUNetTrainerASCUNet_HSLAMamba          HSLA token mixer: bidirectional Mamba instead of self-attention
nnUNetTrainerASCUNet_noAux              without the auxiliary context loss
nnUNetTrainerASCUNet_noZeroInit         without zero initialisation of the context injection and of HSLA
nnUNetTrainerASCUNet_noMirrorSync       the context is not mirrored together with the patch

Differences to nnUNetTrainerBench (everything else, incl. 500 epochs and no TTA, is inherited):
- ASCDataLoader (train + val) adds the context crop of every patch, read from the precomputed context folder
  ($ASC_CONTEXT_DIR, default <preprocessed dataset folder>/context_F4, see nnunetv2.ascunet.scripts.precompute_context).
  nnU-Net's MirrorTransform is replaced by SyncedMirrorTransform, no other transform changes
- loss = nnU-Net loss + 0.2 * ctx_loss, ctx_loss = BCE-with-logits + soft Dice (fp32) of the auxiliary context head
  against avg_pool3d(ctx_target, 2). Train / val losses in the log include the auxiliary term
- the final validation uses ASCPredictor (context per sliding window)
- torch.compile disabled (Mamba blocks)
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgeneratorsv2.helpers.scalar_type import RandomScalar
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from torch import autocast, nn
from typing import Union, Tuple, List

from nnunetv2.ascunet.data.context import get_context_folder
from nnunetv2.ascunet.data.loader import ASCDataLoader, replace_mirror_transform
from nnunetv2.ascunet.inference.predictor import ASCPredictor
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss
from nnunetv2.training.loss.dice import get_tp_fp_fn_tn, MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.ascunet.nnUNetTrainerBench import nnUNetTrainerBench
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.helpers import dummy_context


def build_ascunet_network(architecture_class_name: str,
                           arch_init_kwargs: dict,
                           arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                           num_input_channels: int,
                           num_output_channels: int,
                           enable_deep_supervision: bool = True,
                           **ascunet_config) -> nn.Module:
    # ASCUNet takes the arch_kwargs of PlainConvUNet plans (its CNN part is a PlainConvUNet)
    if architecture_class_name.split('.')[-1] != 'PlainConvUNet':
        raise RuntimeError(f'ASC-UNet needs PlainConvUNet plans, got {architecture_class_name}')
    # imported here so that nnU-Net's trainer discovery (which imports every trainer module) never needs the network
    # module or mamba_ssm
    from nnunetv2.ascunet.nets.asc_unet import build_ascunet_from_plans
    return build_ascunet_from_plans(arch_init_kwargs=arch_init_kwargs,
                                     arch_init_kwargs_req_import=arch_init_kwargs_req_import,
                                     num_input_channels=num_input_channels,
                                     num_output_channels=num_output_channels,
                                     enable_deep_supervision=enable_deep_supervision,
                                     **ascunet_config)


class nnUNetTrainerASCUNet(nnUNetTrainerBench):
    # False: the network has no context branch and the standard nnU-Net data pipeline / steps / predictor are used
    use_context = True
    ctx_loss_weight = 0.2

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.ctx_loss = None  # -> self.initialize
        self.context_folder = None  # -> self.get_dataloaders

    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        return build_ascunet_network(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                      num_input_channels, num_output_channels, enable_deep_supervision,
                                      use_ctx=True, use_hsla=True, ctx_mixer='mamba', hsla_mixer='attn')

    def _do_i_compile(self):
        return False

    def initialize(self):
        super().initialize()
        if self.use_context:
            self.ctx_loss = self._build_ctx_loss()

    def _build_ctx_loss(self):
        # soft targets (region fractions): BCE-with-logits + soft Dice, same building blocks as nnU-Net's region loss
        return DC_and_BCE_loss({},
                               {'batch_dice': self.configuration_manager.batch_dice,
                                'do_bg': True, 'smooth': 1e-5, 'ddp': self.is_ddp},
                               use_ignore_label=False,
                               dice_class=MemoryEfficientSoftDiceLoss)

    def compute_ctx_loss(self, ctx_logits: torch.Tensor, ctx_target: torch.Tensor) -> torch.Tensor:
        # fp32 outside of autocast. The auxiliary head works at half the resolution of the context crop
        with autocast(self.device.type, enabled=False) if self.device.type == 'cuda' else dummy_context():
            return self.ctx_loss(ctx_logits.float(), F.avg_pool3d(ctx_target.float(), 2))

    @staticmethod
    def get_training_transforms(
            patch_size: Union[np.ndarray, Tuple[int]],
            rotation_for_DA: RandomScalar,
            deep_supervision_scales: Union[List, Tuple, None],
            mirror_axes: Tuple[int, ...],
            do_dummy_2d_data_aug: bool,
            use_mask_for_norm: List[bool] = None,
            is_cascaded: bool = False,
            foreground_labels: Union[Tuple[int, ...], List[int]] = None,
            regions: List[Union[List[int], Tuple[int, ...], int]] = None,
            ignore_label: int = None,
    ) -> BasicTransform:
        # nnU-Net's pipeline with the mirroring synchronised to the context. Without context keys in the data dict
        # (_noCtx) SyncedMirrorTransform behaves exactly like MirrorTransform
        transforms = nnUNetTrainerBench.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm, is_cascaded, foreground_labels, regions, ignore_label)
        return replace_mirror_transform(transforms, mirror_axes)

    def get_dataloaders(self):
        if not self.use_context:
            return super().get_dataloaders()

        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        self.context_folder = get_context_folder(self.preprocessed_dataset_folder_base)
        self.print_to_log_file(f'context folder: {self.context_folder}')

        # we use the patch size to determine whether we need 2D or 3D dataloaders. We also use it to determine whether
        # we need to use dummy 2D augmentation (in case of 3D training) and what our initial patch size should be
        patch_size = self.configuration_manager.patch_size

        # needed for deep supervision: how much do we need to downscale the segmentation targets for the different
        # outputs?
        deep_supervision_scales = self._get_deep_supervision_scales()

        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        # training pipeline
        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label)

        # validation pipeline
        val_transforms = self.get_validation_transforms(deep_supervision_scales,
                                                        is_cascaded=self.is_cascaded,
                                                        foreground_labels=self.label_manager.foreground_labels,
                                                        regions=self.label_manager.foreground_regions if
                                                        self.label_manager.has_regions else None,
                                                        ignore_label=self.label_manager.ignore_label)

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        # the loaders raise a FileNotFoundError with instructions if the context of any case is missing
        dl_tr = ASCDataLoader(dataset_tr, self.batch_size,
                                   initial_patch_size,
                                   self.configuration_manager.patch_size,
                                   self.label_manager,
                                   oversample_foreground_percent=self.oversample_foreground_percent,
                                   sampling_probabilities=None, pad_sides=None, transforms=tr_transforms,
                                   probabilistic_oversampling=self.probabilistic_oversampling,
                                   context_folder=self.context_folder)
        dl_val = ASCDataLoader(dataset_val, self.batch_size,
                                    self.configuration_manager.patch_size,
                                    self.configuration_manager.patch_size,
                                    self.label_manager,
                                    oversample_foreground_percent=self.oversample_foreground_percent,
                                    sampling_probabilities=None, pad_sides=None, transforms=val_transforms,
                                    probabilistic_oversampling=self.probabilistic_oversampling,
                                    context_folder=self.context_folder)

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(data_loader=dl_tr, transform=None,
                                                        num_processes=allowed_num_processes,
                                                        num_cached=max(6, allowed_num_processes // 2), seeds=None,
                                                        pin_memory=self.device.type == 'cuda', wait_time=0.002)
            mt_gen_val = NonDetMultiThreadedAugmenter(data_loader=dl_val,
                                                      transform=None, num_processes=max(1, allowed_num_processes // 2),
                                                      num_cached=max(3, allowed_num_processes // 4), seeds=None,
                                                      pin_memory=self.device.type == 'cuda',
                                                      wait_time=0.002)
        # # let's get this party started
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val

    def train_step(self, batch: dict) -> dict:
        if not self.use_context:
            return super().train_step(batch)
        data = batch['data']
        target = batch['target']
        context = batch['context']
        ctx_target = batch['ctx_target']

        data = data.to(self.device, non_blocking=True)
        context = context.to(self.device, non_blocking=True)
        ctx_target = ctx_target.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        # Autocast can be annoying
        # If the device_type is 'cpu' then it's slow as heck and needs to be disabled.
        # If the device_type is 'mps' then it will complain that mps is not implemented, even if enabled=False is set. Whyyyyyyy. (this is why we don't make use of enabled=False)
        # So autocast will only be active if we have a cuda device.
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output, ctx_logits = self.network(data, context, return_aux=True)
            # del data
            l_seg = self.loss(output, target)
        l_ctx = self.compute_ctx_loss(ctx_logits, ctx_target)
        l = l_seg + self.ctx_loss_weight * l_ctx

        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {'loss': l.detach().cpu().numpy(), 'ctx_loss': l_ctx.detach().cpu().numpy()}

    def on_train_epoch_end(self, train_outputs: List[dict]):
        super().on_train_epoch_end(train_outputs)
        if 'ctx_loss' in train_outputs[0]:
            # local rank only, the aux term is included in train_loss
            self.print_to_log_file(f"train ctx_loss {np.mean([o['ctx_loss'] for o in train_outputs]):.4f}")

    def validation_step(self, batch: dict) -> dict:
        if not self.use_context:
            return super().validation_step(batch)
        data = batch['data']
        target = batch['target']
        context = batch['context']
        ctx_target = batch['ctx_target']

        data = data.to(self.device, non_blocking=True)
        context = context.to(self.device, non_blocking=True)
        ctx_target = ctx_target.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        # Autocast can be annoying
        # If the device_type is 'cpu' then it's slow as heck and needs to be disabled.
        # If the device_type is 'mps' then it will complain that mps is not implemented, even if enabled=False is set. Whyyyyyyy. (this is why we don't make use of enabled=False)
        # So autocast will only be active if we have a cuda device.
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output, ctx_logits = self.network(data, context, return_aux=True)
            del data, context
            l_seg = self.loss(output, target)
        l_ctx = self.compute_ctx_loss(ctx_logits, ctx_target)
        l = l_seg + self.ctx_loss_weight * l_ctx

        # we only need the output with the highest output resolution (if DS enabled)
        if self.enable_deep_supervision:
            output = output[0]
            target = target[0]

        # the following is needed for online evaluation. Fake dice (green line)
        axes = [0] + list(range(2, output.ndim))

        if self.label_manager.has_regions:
            predicted_segmentation_onehot = (torch.sigmoid(output) > 0.5).long()
        else:
            # no need for softmax
            output_seg = output.argmax(1)[:, None]
            predicted_segmentation_onehot = torch.zeros(output.shape, device=output.device, dtype=torch.float32)
            predicted_segmentation_onehot.scatter_(1, output_seg, 1)
            del output_seg

        if self.label_manager.has_ignore_label:
            if not self.label_manager.has_regions:
                mask = (target != self.label_manager.ignore_label).float()
                # CAREFUL that you don't rely on target after this line!
                target[target == self.label_manager.ignore_label] = 0
            else:
                if target.dtype == torch.bool:
                    mask = ~target[:, -1:]
                else:
                    mask = 1 - target[:, -1:]
                # CAREFUL that you don't rely on target after this line!
                target = target[:, :-1]
        else:
            mask = None

        tp, fp, fn, _ = get_tp_fp_fn_tn(predicted_segmentation_onehot, target, axes=axes, mask=mask)

        tp_hard = tp.detach().cpu().numpy()
        fp_hard = fp.detach().cpu().numpy()
        fn_hard = fn.detach().cpu().numpy()
        if not self.label_manager.has_regions:
            # if we train with regions all segmentation heads predict some kind of foreground. In conventional
            # (softmax training) there needs tobe one output for the background. We are not interested in the
            # background Dice
            # [1:] in order to remove background
            tp_hard = tp_hard[1:]
            fp_hard = fp_hard[1:]
            fn_hard = fn_hard[1:]

        return {'loss': l.detach().cpu().numpy(), 'ctx_loss': l_ctx.detach().cpu().numpy(),
                'tp_hard': tp_hard, 'fp_hard': fp_hard, 'fn_hard': fn_hard}

    def on_validation_epoch_end(self, val_outputs: List[dict]):
        super().on_validation_epoch_end(val_outputs)
        if 'ctx_loss' in val_outputs[0]:
            self.print_to_log_file(f"val ctx_loss {np.mean([o['ctx_loss'] for o in val_outputs]):.4f}")

    def perform_actual_validation(self, save_probabilities: bool = False):
        if not self.use_context:
            return super().perform_actual_validation(save_probabilities)
        # nnUNetTrainer.perform_actual_validation instantiates nnUNetPredictor through its module level name. Swap in
        # ASCPredictor (same constructor and interface) for the duration of the call so that everything else
        # (no-TTA logic, export, metrics) stays as it is
        base_module = sys.modules[nnUNetTrainer.__module__]
        original_predictor_class = base_module.nnUNetPredictor
        base_module.nnUNetPredictor = ASCPredictor
        try:
            super().perform_actual_validation(save_probabilities)
        finally:
            base_module.nnUNetPredictor = original_predictor_class


class nnUNetTrainerASCUNet_noHSLA(nnUNetTrainerASCUNet):
    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        return build_ascunet_network(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                      num_input_channels, num_output_channels, enable_deep_supervision,
                                      use_ctx=True, use_hsla=False, ctx_mixer='mamba', hsla_mixer='attn')


class nnUNetTrainerASCUNet_noCtx(nnUNetTrainerASCUNet):
    use_context = False

    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        return build_ascunet_network(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                      num_input_channels, num_output_channels, enable_deep_supervision,
                                      use_ctx=False, use_hsla=True, ctx_mixer='mamba', hsla_mixer='attn')


class nnUNetTrainerASCUNet_CtxConv(nnUNetTrainerASCUNet):
    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        return build_ascunet_network(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                      num_input_channels, num_output_channels, enable_deep_supervision,
                                      use_ctx=True, use_hsla=True, ctx_mixer='convpyr', hsla_mixer='attn')


class nnUNetTrainerASCUNet_HSLAMamba(nnUNetTrainerASCUNet):
    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        return build_ascunet_network(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                      num_input_channels, num_output_channels, enable_deep_supervision,
                                      use_ctx=True, use_hsla=True, ctx_mixer='mamba', hsla_mixer='mamba')


class nnUNetTrainerASCUNet_noAux(nnUNetTrainerASCUNet):
    """no auxiliary context supervision: the aux head is still evaluated (logged) but its loss weight is 0"""
    ctx_loss_weight = 0.0


class nnUNetTrainerASCUNet_noZeroInit(nnUNetTrainerASCUNet):
    """
    no zero initialisation: the injection projections keep PyTorch's default Linear init and HSLA's alpha starts at 1,
    so the context and HSLA paths perturb the CNN from the first iteration on
    """
    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        net = build_ascunet_network(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                     num_input_channels, num_output_channels, enable_deep_supervision,
                                     use_ctx=True, use_hsla=True, ctx_mixer='mamba', hsla_mixer='attn')
        for m in net.ctx_inject:
            m.proj.reset_parameters()
        nn.init.ones_(net.hsla.alpha)
        return net


class nnUNetTrainerASCUNet_noMirrorSync(nnUNetTrainerASCUNet):
    """
    alignment ablation: nnU-Net's MirrorTransform flips only image and segmentation, the context crop is never
    flipped (centre alignment kept, orientation consistency lost for mirrored samples). Inference is unchanged
    (no mirroring at test time)
    """
    @staticmethod
    def get_training_transforms(
            patch_size: Union[np.ndarray, Tuple[int]],
            rotation_for_DA: RandomScalar,
            deep_supervision_scales: Union[List, Tuple, None],
            mirror_axes: Tuple[int, ...],
            do_dummy_2d_data_aug: bool,
            use_mask_for_norm: List[bool] = None,
            is_cascaded: bool = False,
            foreground_labels: Union[Tuple[int, ...], List[int]] = None,
            regions: List[Union[List[int], Tuple[int, ...], int]] = None,
            ignore_label: int = None,
    ) -> BasicTransform:
        return nnUNetTrainerBench.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm, is_cascaded, foreground_labels, regions, ignore_label)


class nnUNetTrainerASCUNet_CtxConv_noHSLA(nnUNetTrainerASCUNet):
    """CNN only (no Mamba, no Transformer): conv pyramid context branch (same crop / injection / aux loss), no HSLA"""
    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        return build_ascunet_network(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                      num_input_channels, num_output_channels, enable_deep_supervision,
                                      use_ctx=True, use_hsla=False, ctx_mixer='convpyr', hsla_mixer='attn')
