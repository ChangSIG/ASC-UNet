import pytest
import torch
from torch import nn

from conftest import ARCH_CLASS, ARCH_KWARGS, ARCH_REQ_IMPORT, NUM_CLASSES, PATCH, CTX, make_inputs
from nnunetv2.ascunet.nets.asc_unet import ASCUNet, ContextConvPyramid, build_ascunet_from_plans
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

HSLA_K = 64
CONFIGS = {
    'full': dict(use_ctx=True, use_hsla=True, ctx_mixer='mamba', hsla_mixer='attn'),
    'noCtx': dict(use_ctx=False, use_hsla=True, ctx_mixer='mamba', hsla_mixer='attn'),
    'noHSLA': dict(use_ctx=True, use_hsla=False, ctx_mixer='mamba', hsla_mixer='attn'),
    'CtxConv': dict(use_ctx=True, use_hsla=True, ctx_mixer='convpyr', hsla_mixer='attn'),
    'HSLAMamba': dict(use_ctx=True, use_hsla=True, ctx_mixer='mamba', hsla_mixer='mamba'),
    'CtxConv_noHSLA': dict(use_ctx=True, use_hsla=False, ctx_mixer='convpyr', hsla_mixer='attn'),
}


def build(cfg, deep_supervision=True, seed=0) -> ASCUNet:
    torch.manual_seed(seed)
    return build_ascunet_from_plans(ARCH_KWARGS, ARCH_REQ_IMPORT, 1, NUM_CLASSES, deep_supervision, hsla_k=HSLA_K,
                                    **cfg)


def build_plain(deep_supervision=True, seed=1) -> nn.Module:
    torch.manual_seed(seed)
    return get_network_from_plans(ARCH_CLASS, ARCH_KWARGS, ARCH_REQ_IMPORT, 1, NUM_CLASSES, allow_init=True,
                                  deep_supervision=deep_supervision)


def perturb_zero_init(net: ASCUNet, seed=123):
    """makes the zero initialised parts non-zero, so that all branches contribute to the output"""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if net.ctx_inject is not None:
            for m in net.ctx_inject:
                m.proj.weight.copy_(torch.randn(m.proj.weight.shape, generator=g) * 0.1)
                m.proj.bias.copy_(torch.randn(m.proj.bias.shape, generator=g) * 0.1)
        if net.hsla is not None:
            net.hsla.alpha.copy_(torch.randn(net.hsla.alpha.shape, generator=g))
        if isinstance(net.ctx_mixer, ContextConvPyramid):
            p = net.ctx_mixer
            for m in (p.local[-1], p.global_proj, *p.up):
                m.weight.copy_(torch.randn(m.weight.shape, generator=g) * 0.05)


def max_abs_diff(a, b):
    if isinstance(a, (list, tuple)):
        return max(max_abs_diff(i, j) for i, j in zip(a, b))
    return (a.float() - b.float()).abs().max().item()


def test_state_dict_contains_plain_unet():
    net, plain = build(CONFIGS['full']), build_plain()
    missing = set(plain.state_dict()) - set(net.state_dict())
    assert not missing, sorted(missing)[:5]


@pytest.mark.parametrize('name', ['full', 'CtxConv', 'HSLAMamba'])
def test_zero_init_equals_plain_unet(name):
    """with zero initialised injection and alpha, ASC-UNet computes exactly the PlainConvUNet output"""
    net, plain = build(CONFIGS[name]), build_plain()
    sd = net.state_dict()
    sd.update(plain.state_dict())
    net.load_state_dict(sd)
    net.eval(), plain.eval()
    x, ctx = make_inputs()
    with torch.no_grad():
        assert max_abs_diff(net(x, ctx), plain(x)) < 1e-5


@pytest.mark.parametrize('name', list(CONFIGS))
def test_forward_backward(name):
    net = build(CONFIGS[name])
    perturb_zero_init(net)
    x, ctx = make_inputs()
    out, ctx_logits = net(x, ctx, return_aux=True)
    assert isinstance(out, list) and out[0].shape == (1, NUM_CLASSES, PATCH, PATCH, PATCH)
    if CONFIGS[name]['use_ctx']:
        assert ctx_logits.shape == (1, NUM_CLASSES, CTX // 2, CTX // 2, CTX // 2)
        loss = out[0].mean() + ctx_logits.mean()
    else:
        assert ctx_logits is None
        loss = out[0].mean()
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.requires_grad]
    assert all(g is None or torch.isfinite(g).all() for g in grads)


def test_branches_change_the_output():
    net = build(CONFIGS['full'])
    perturb_zero_init(net)
    net.eval()
    x, ctx = make_inputs()
    with torch.no_grad():
        with_ctx = net(x, ctx)[0]
        without_ctx = net(x)[0]
    assert max_abs_diff(with_ctx, without_ctx) > 1e-4


def test_deep_supervision_off():
    net = build(CONFIGS['full'], deep_supervision=False)
    x, ctx = make_inputs()
    with torch.no_grad():
        out = net(x, ctx)
    assert torch.is_tensor(out) and out.shape == (1, NUM_CLASSES, PATCH, PATCH, PATCH)


def test_parameter_overhead():
    """the context branch and HSLA add about 0.6 M parameters to the 31.2 M of the PlainConvUNet"""
    n = lambda m: sum(p.numel() for p in m.parameters())
    extra = n(build(CONFIGS['full'])) - n(build_plain())
    assert 0.5e6 < extra < 0.7e6, extra


def test_invalid_switches():
    with pytest.raises(AssertionError):
        build(dict(use_ctx=True, use_hsla=True, ctx_mixer='lstm', hsla_mixer='attn'))
    with pytest.raises(AssertionError):
        build(dict(use_ctx=True, use_hsla=True, ctx_mixer='mamba', hsla_mixer='lstm'))
