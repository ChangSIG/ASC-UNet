"""
Mamba helpers shared by the U-Mamba, SegMamba and ASC-UNet implementations.

Training always uses the official CUDA kernels of mamba_ssm. A pure PyTorch fallback (MambaRef / selective_scan_ref,
same parameters and maths as mamba_ssm 2.3.2 Mamba-1) exists only so that wiring and shapes can be unit-tested on the
CPU or on machines without mamba_ssm. It is enabled with ASC_ALLOW_MAMBA_FALLBACK=1 and then used whenever mamba_ssm is
missing or no CUDA device is available; it is far too slow for real training.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def _fallback_allowed() -> bool:
    return os.environ.get('ASC_ALLOW_MAMBA_FALLBACK', '0') == '1'


def _missing(what: str):
    raise ImportError(f"{what} requires mamba_ssm (and causal_conv1d). Install it in this environment, or set "
                      f"ASC_ALLOW_MAMBA_FALLBACK=1 to use the slow pure PyTorch reference (unit tests only).")


def get_mamba_cls():
    if _fallback_allowed() and not torch.cuda.is_available():
        return MambaRef
    try:
        from mamba_ssm.modules.mamba_simple import Mamba
        return Mamba
    except ImportError:
        if _fallback_allowed():
            return MambaRef
        _missing('Mamba')


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    """
    Same semantics as mamba_ssm.ops.selective_scan_interface.selective_scan_ref for real A and input-dependent B, C.
    u, delta, z: (b, d, l); A: (d, n); B, C: (b, n, l); D, delta_bias: (d,)
    """
    dtype_in = u.dtype
    u, delta = u.float(), delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    B, C = B.float(), C.float()
    x = u.new_zeros((u.shape[0], A.shape[0], A.shape[1]))
    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
    deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)
    ys = []
    # unbind instead of indexing [:, :, i]: the backward of every index op allocates a full size (b, d, l, n) zero
    # gradient, which makes the backward O(l^2) in time and memory
    for deltaA_i, deltaB_u_i, C_i in zip(deltaA.unbind(2), deltaB_u.unbind(2), C.unbind(2)):
        x = deltaA_i * x + deltaB_u_i
        ys.append(torch.einsum('bdn,bn->bd', x, C_i))
    y = torch.stack(ys, dim=2)
    out = y if D is None else y + u * D[:, None]
    if z is not None:
        out = out * F.silu(z)
    return out.to(dtype_in)


def selective_scan(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    if _fallback_allowed() and not u.is_cuda:
        return selective_scan_ref(u, delta, A, B, C, D, z, delta_bias, delta_softplus)
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except ImportError:
        if not _fallback_allowed():
            _missing('selective_scan')
        return selective_scan_ref(u, delta, A, B, C, D, z, delta_bias, delta_softplus)
    return selective_scan_fn(u, delta, A, B, C, D, z=z, delta_bias=delta_bias, delta_softplus=delta_softplus)


def causal_conv1d_silu(x, weight, bias):
    """x: (b, d, l), weight: (d, w), bias: (d,) -> silu(causal depthwise conv1d(x))"""
    try:
        from causal_conv1d import causal_conv1d_fn
    except ImportError:
        causal_conv1d_fn = None
    if causal_conv1d_fn is not None and x.is_cuda:
        return causal_conv1d_fn(x=x, weight=weight, bias=bias, activation='silu')
    w = weight.shape[-1]
    return F.silu(F.conv1d(x, weight[:, None], bias, padding=w - 1, groups=x.shape[1])[..., :x.shape[-1]])


class MambaRef(nn.Module):
    """Pure PyTorch Mamba-1 with the parameter names and initialisation of mamba_ssm.modules.mamba_simple.Mamba."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto", dt_min=0.001, dt_max=0.1,
                 dt_init_floor=1e-4, conv_bias=True, bias=False, **kwargs):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner,
                                padding=d_conv - 1, bias=conv_bias)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
                       ).clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.dt_proj.bias._no_reinit = True
        A = torch.arange(1, d_state + 1, dtype=torch.float32)[None].repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, hidden_states):
        l = hidden_states.shape[1]
        xz = self.in_proj(hidden_states).transpose(1, 2)  # (b, 2d, l)
        x, z = xz.chunk(2, dim=1)
        x = causal_conv1d_silu(x, self.conv1d.weight[:, 0], self.conv1d.bias)
        x_dbl = self.x_proj(x.transpose(1, 2))  # (b, l, r + 2n)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = (dt @ self.dt_proj.weight.t()).transpose(1, 2)  # (b, d, l), bias added inside the scan
        A = -torch.exp(self.A_log.float())
        y = selective_scan_ref(x, dt, A, B.transpose(1, 2), C.transpose(1, 2), self.D.float(), z=z,
                               delta_bias=self.dt_proj.bias.float(), delta_softplus=True)
        assert y.shape[-1] == l
        return self.out_proj(y.transpose(1, 2))
