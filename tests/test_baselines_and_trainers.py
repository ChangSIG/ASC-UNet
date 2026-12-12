import importlib.util

import pytest
import torch

import nnunetv2
from conftest import ARCH_KWARGS, ARCH_REQ_IMPORT, NUM_CLASSES
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

TRAINERS = {
    'nnUNetTrainerBench': None,
    'nnUNetTrainerBench_UMambaBot': None,
    'nnUNetTrainerBench_SegMamba': None,
    'nnUNetTrainerBench_SwinUNETR': None,
    # use_ctx, use_hsla, ctx_mixer, hsla_mixer
    'nnUNetTrainerASCUNet': (True, True, 'mamba', 'attn'),
    'nnUNetTrainerASCUNet_noCtx': (False, True, 'mamba', 'attn'),
    'nnUNetTrainerASCUNet_noHSLA': (True, False, 'mamba', 'attn'),
    'nnUNetTrainerASCUNet_CtxConv_noHSLA': (True, False, 'convpyr', 'attn'),
    'nnUNetTrainerASCUNet_CtxConv': (True, True, 'convpyr', 'attn'),
    'nnUNetTrainerASCUNet_HSLAMamba': (True, True, 'mamba', 'mamba'),
    'nnUNetTrainerASCUNet_noAux': (True, True, 'mamba', 'attn'),
    'nnUNetTrainerASCUNet_noZeroInit': (True, True, 'mamba', 'attn'),
    'nnUNetTrainerASCUNet_noMirrorSync': (True, True, 'mamba', 'attn'),
}
TRAINER_FOLDER = nnunetv2.__path__[0] + '/training/nnUNetTrainer'


def find_trainer(name):
    cls = recursive_find_python_class(TRAINER_FOLDER, name, 'nnunetv2.training.nnUNetTrainer')
    assert cls is not None, f'{name} not found by nnU-Net'
    return cls


@pytest.mark.parametrize('name', list(TRAINERS))
def test_trainer_discovery(name):
    find_trainer(name)


@pytest.mark.parametrize('name', [k for k, v in TRAINERS.items() if v is not None])
def test_ascunet_trainer_networks(name):
    use_ctx, use_hsla, ctx_mixer, hsla_mixer = TRAINERS[name]
    cls = find_trainer(name)
    net = cls.build_network_architecture('dynamic_network_architectures.architectures.unet.PlainConvUNet',
                                         ARCH_KWARGS, ARCH_REQ_IMPORT, 1, NUM_CLASSES, True)
    assert net.use_ctx == use_ctx and net.use_hsla == use_hsla
    if use_ctx:
        assert net.ctx_mixer_type == ctx_mixer
    if use_hsla:
        assert net.hsla_mixer_type == hsla_mixer
    zero = name != 'nnUNetTrainerASCUNet_noZeroInit'
    if use_ctx:
        assert all((m.proj.weight.abs().sum() == 0) == zero for m in net.ctx_inject)
    if use_hsla:
        assert bool((net.hsla.alpha == 0).all()) == zero


def test_trainer_switches():
    assert find_trainer('nnUNetTrainerASCUNet').ctx_loss_weight == 0.2
    assert find_trainer('nnUNetTrainerASCUNet_noAux').ctx_loss_weight == 0.0
    assert find_trainer('nnUNetTrainerASCUNet_noCtx').use_context is False


def test_umamba_bot():
    from nnunetv2.ascunet.nets.umamba_bot import get_umamba_bot_from_plans
    net = get_umamba_bot_from_plans(ARCH_KWARGS, ARCH_REQ_IMPORT, 1, NUM_CLASSES, deep_supervision=True,
                                    n_blocks_per_stage=ARCH_KWARGS['n_conv_per_stage'])
    assert [len(s.blocks) for s in net.encoder.stages] == ARCH_KWARGS['n_conv_per_stage']
    out = net(torch.randn(1, 1, 64, 64, 64))
    assert out[0].shape == (1, NUM_CLASSES, 64, 64, 64)


def test_segmamba():
    from nnunetv2.ascunet.nets.segmamba import SegMamba
    net = SegMamba(in_chans=1, out_chans=NUM_CLASSES)
    out = net(torch.randn(1, 1, 32, 32, 32))
    assert out.shape == (1, NUM_CLASSES, 32, 32, 32)


@pytest.mark.skipif(importlib.util.find_spec('monai') is None, reason='monai is not installed')
def test_swinunetr():
    from nnunetv2.ascunet.nets.swinunetr import build_swinunetr
    net = build_swinunetr(1, NUM_CLASSES)
    out = net(torch.randn(1, 1, 64, 64, 64))
    assert out.shape == (1, NUM_CLASSES, 64, 64, 64)
