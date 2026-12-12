"""
SwinUNETR baseline: Hatamizadeh et al., "Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in
MRI Images", BrainLes 2021 (arXiv 2201.01266).

The network is MONAI's monai.networks.nets.SwinUNETR, used unchanged. This module only builds it and checks the input
size. monai is imported lazily (inside build_swinunetr) so that nnU-Net's trainer discovery, which imports every
module under training/nnUNetTrainer, keeps working when monai is not installed.

Network configuration (v1, the configuration of the paper's BraTS model):
- feature_size 48, depths (2, 2, 2, 2), num_heads (3, 6, 12, 24), window size 7, patch size 2 (MONAI defaults)
- instance norm in the convolutional encoder / decoder blocks, normalize=True (MONAI defaults)
- no dropout, no attention dropout, no drop path (MONAI defaults)
- use_v2=False (the v2 residual conv blocks in front of each Swin stage are not used)
- in_channels 1 (CT), out_channels 3 (sigmoid regions kidney / masses / tumor), spatial_dims 3

Differences to the official SwinUNETR training, all from the shared protocol (see nnUNetTrainerBench):
- training pipeline of nnU-Net: 3d_fullres preprocessing (1.0 x 0.78 x 0.78 mm), 128^3 patches, batch 2, nnU-Net data
  augmentation, 250 iterations per epoch, 500 epochs, fp16 autocast
- loss: nnU-Net's region loss (soft Dice + BCE on the 3 sigmoid outputs)
- optimizer: AdamW(lr 1e-4, weight decay 1e-5) on all parameters, fused on CUDA. The learning rate follows nnU-Net's
  poly schedule (exponent 0.9) over all epochs without warmup, not the linear warmup + cosine schedule of the official
  scripts
- nnU-Net's gradient clipping (max norm 12) is kept
- nnU-Net's sliding window inference (step 0.5, gaussian weighting, no mirroring) instead of MONAI's
  sliding_window_inference
- trained from scratch, no self-supervised pretrained Swin weights
- MONAI's weight initialisation (nnU-Net's InitWeights_He is not applied)
- no deep supervision (the network has a single full resolution output)
"""
import importlib.util
import inspect
from typing import Sequence

import torch.nn as nn

# patch embedding (stride 2) + 4 patch merging stages: every spatial input dimension must be divisible by 2 ** 5
SWINUNETR_SIZE_DIVISOR = 32
# Only used for the img_size argument of MONAI < 1.5 (deprecated in 1.3, removed in 1.5), and only where it is still a
# required argument. It is a construction time size check without any effect on the weights, so a constant suffices:
# this is the 3d_fullres patch size. The trainer checks the patch size of the plans with check_swinunetr_input_size
SWINUNETR_DEFAULT_IMG_SIZE = (128, 128, 128)


def _import_swinunetr():
    try:
        from monai.networks.nets import SwinUNETR
    except ImportError as e:
        if importlib.util.find_spec('monai') is None:
            raise ImportError("SwinUNETR requires MONAI, which is not installed in this environment. Install it "
                              "without changing torch / numpy: pip install monai --no-deps") from e
        # installed with --no-deps, but broken (missing dependency, incompatible version, ...)
        raise ImportError(f"MONAI is installed, but monai.networks.nets.SwinUNETR could not be imported: {e}") from e
    return SwinUNETR


def check_swinunetr_input_size(patch_size: Sequence[int]):
    bad = [int(p) for p in patch_size if int(p) % SWINUNETR_SIZE_DIVISOR != 0]
    if len(bad) > 0:
        raise ValueError(f"SwinUNETR needs every spatial input dimension to be divisible by {SWINUNETR_SIZE_DIVISOR}. "
                         f"Got patch size {tuple(int(p) for p in patch_size)}")


def build_swinunetr(num_input_channels: int, num_output_channels: int, feature_size: int = 48,
                    use_checkpoint: bool = False,
                    img_size: Sequence[int] = SWINUNETR_DEFAULT_IMG_SIZE) -> nn.Module:
    """
    use_checkpoint: MONAI's gradient checkpointing of the Swin blocks. Saves GPU memory at the cost of speed and does
    not change the parameters or state_dict keys.
    """
    SwinUNETR = _import_swinunetr()
    # MONAI's deprecation decorator uses functools.wraps, so the signature is the one of the original __init__
    params = inspect.signature(SwinUNETR.__init__).parameters

    kwargs = {
        'in_channels': num_input_channels,
        'out_channels': num_output_channels,
        'feature_size': feature_size,
        'spatial_dims': 3,
        'use_checkpoint': use_checkpoint,
    }
    # MONAI < 1.5 requires img_size (since 1.3 the actual input size is checked in forward instead). Pass it only while
    # it is required: a deprecated argument that is past its removal version raises in MONAI's deprecated_arg wrapper
    if 'img_size' in params and params['img_size'].default is inspect.Parameter.empty:
        check_swinunetr_input_size(img_size)
        kwargs['img_size'] = tuple(img_size)
    # v1 network. use_v2 defaults to False anyway, be explicit in case that ever changes
    if 'use_v2' in params:
        kwargs['use_v2'] = False
    return SwinUNETR(**kwargs)
