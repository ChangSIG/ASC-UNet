"""
Shared fixtures. The tests run on the CPU and need neither the dataset nor the CUDA kernels of mamba_ssm: the pure
PyTorch Mamba reference of nnunetv2.ascunet.mamba_utils is enabled below.
"""
import os

os.environ.setdefault('ASC_ALLOW_MAMBA_FALLBACK', '1')
os.environ.setdefault('nnUNet_compile', 'f')

import pytest  # noqa: E402
import torch  # noqa: E402

# 3d_fullres plans of KiTS23 (PlainConvUNet, 6 stages)
ARCH_CLASS = 'dynamic_network_architectures.architectures.unet.PlainConvUNet'
ARCH_KWARGS = {
    'n_stages': 6,
    'features_per_stage': [32, 64, 128, 256, 320, 320],
    'conv_op': 'torch.nn.modules.conv.Conv3d',
    'kernel_sizes': [[3, 3, 3]] * 6,
    'strides': [[1, 1, 1]] + [[2, 2, 2]] * 5,
    'n_conv_per_stage': [2] * 6,
    'n_conv_per_stage_decoder': [2] * 5,
    'conv_bias': True,
    'norm_op': 'torch.nn.modules.instancenorm.InstanceNorm3d',
    'norm_op_kwargs': {'eps': 1e-05, 'affine': True},
    'dropout_op': None,
    'dropout_op_kwargs': None,
    'nonlin': 'torch.nn.LeakyReLU',
    'nonlin_kwargs': {'inplace': True},
}
ARCH_REQ_IMPORT = ['conv_op', 'norm_op', 'dropout_op', 'nonlin']
NUM_CLASSES = 3  # regions kidney, masses, tumor
# reduced sizes for the CPU: patch 64^3 with a 48^3 context crop keeps the geometry of 128^3 / 96^3
PATCH = 64
CTX = 48


@pytest.fixture(autouse=True)
def _limit_threads():
    torch.set_num_threads(min(4, os.cpu_count() or 1))


def make_inputs(b=1, seed=0, patch=PATCH, ctx=CTX):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((b, 1, patch, patch, patch), generator=g)
    c = torch.cat((torch.randn((b, 1, ctx, ctx, ctx), generator=g), torch.ones((b, 1, ctx, ctx, ctx))), 1)
    c[:, :, :4] = 0  # some out-of-volume context (image 0, valid 0)
    return x, c
