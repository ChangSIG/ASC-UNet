"""
SegMamba, nnU-Net integration.

Xing, Z., Ye, T., Yang, Y., Liu, G., Zhu, L. (2024). SegMamba: Long-range Sequential Modeling Mamba For 3D Medical
Image Segmentation. MICCAI 2024, arXiv:2401.13560

Network (re-implemented from the paper and the released code). Shapes for a 128^3 patch:
- encoder (MambaEncoder), 4 levels with dims [48, 96, 192, 384] and depths [2, 2, 2, 2]:
    level 0: stem Conv3d(in, 48, k7, s2, p3)          -> 48  x 64^3 (262,144 tokens, num_slices 64)
    level 1: InstanceNorm3d + Conv3d(k2, s2)          -> 96  x 32^3 ( 32,768 tokens, num_slices 32)
    level 2: InstanceNorm3d + Conv3d(k2, s2)          -> 192 x 16^3 (  4,096 tokens, num_slices 16)
    level 3: InstanceNorm3d + Conv3d(k2, s2)          -> 384 x  8^3 (    512 tokens, num_slices  8)
  every level: GSC -> depths[i] MambaLayers (x + ToM(LN(x)), tokens = all voxels, last axis fastest). The level output
  that is passed to the decoder is InstanceNorm3d + channel MLP (1x1 conv, GELU, 1x1 conv, hidden 2 * dim) of the main
  path; the main path itself continues without the MLP
- ToM (tri-orientated Mamba): Mamba-1 with ONE in_proj / out_proj shared by three scan directions, each direction
  with its own causal depthwise conv1d, x_proj, dt_proj, A_log and D:
    forward      tokens in C order (z slowest, x fastest)
    backward     the same sequence flipped
    inter-slice  the sequence is split into num_slices chunks (one chunk = one z slice) which are interleaved, so the
                 scan visits the same (y, x) position in consecutive slices before moving on (bimamba 'v3' order)
  each direction is gated with silu(z) inside its selective scan, mapped back to C order, the three outputs are
  summed and projected with out_proj. num_slices is the size of the first spatial axis of the level, so other input
  sizes work as well
- decoder: UNETR style, MONAI UnetResBlock semantics (conv3-IN-LReLU(0.01)-conv3-IN, residual 1x1 conv + IN when the
  channels change, add, LReLU):
    encoder1 on the raw input (in -> 48 @ 128^3), encoder2..4 on the level outputs 0..2 (48 -> 96 @ 64^3,
    96 -> 192 @ 32^3, 192 -> 384 @ 16^3), encoder5 on level output 3 (384 -> 768 @ 8^3)
    decoder5..2 (UnetrUpBlock: ConvTranspose3d k2 s2, concat skip, UnetResBlock): 768 -> 384 (+ encoder4),
    384 -> 192 (+ encoder3), 192 -> 96 (+ encoder2), 96 -> 48 (+ encoder1)
    decoder1 UnetResBlock 48 -> 48, out 1x1 conv 48 -> num classes. No deep supervision
- init: PyTorch defaults for all convs / linears (as MONAI and SegMamba), Mamba-1 initialisation for the SSM parameters

Differences to the paper / official SegMamba:
- the selective scans use the official mamba_ssm / causal_conv1d kernels through nnunetv2.ascunet.mamba_utils, not the
  modified mamba_ssm fork that ships with SegMamba (it installs under the same package name and would replace the
  official one). Same computation; the pure PyTorch fallback of mamba_utils is for unit tests only
- every scan direction gets mamba_ssm's Mamba-1 initialisation (dt_proj weight and bias, S4D-real A_log, D = 1)
- Mamba layers (LayerNorm + ToM + residual) run in fp32 with autocast disabled, as U-Mamba does
- MONAI's UnetrBasicBlock / UnetrUpBlock / UnetOutBlock are re-implemented in plain PyTorch with MONAI's layer choices
  (no conv bias except in the output conv, InstanceNorm3d(affine=False), LeakyReLU(0.01))
- the stem is a plain Conv3d. The paper calls it depth-wise; with one input channel both are the same
- architecture details follow the released implementation where the arXiv text (v4) differs: GSC sums its two
  branches (paper Eq. 2: pixel-wise product) and the per-level IN + MLP only produces the level output (paper Eq. 1:
  z = MLP(LN(z)) + z inside every TSMamba block). The feature-level uncertainty estimation of arXiv v4 (Eq. 4) is not
  implemented
- training follows the shared protocol (nnU-Net SGD + poly LR, region DC + BCE, nnU-Net augmentation, 500 epochs),
  not the paper's (CE loss, 1000 epochs)
"""
import math
from typing import List, Sequence, Tuple

import torch
from torch import nn

from nnunetv2.ascunet.mamba_utils import causal_conv1d_silu, selective_scan
from nnunetv2.utilities.helpers import dummy_context


def to_inter_slice_order(t: torch.Tensor, num_slices: int) -> torch.Tensor:
    """
    (b, c, l) in C order -> (b, c, l) in inter-slice order. The sequence is split into num_slices chunks of length
    l // num_slices that are interleaved: new position j * num_slices + s holds old position s * (l // num_slices) + j.
    Same as torch.stack(t.chunk(num_slices, -1), -1).flatten(-2)
    """
    b, c, l = t.shape
    assert l % num_slices == 0, f"sequence length {l} is not divisible by num_slices {num_slices}"
    return t.reshape(b, c, num_slices, l // num_slices).transpose(2, 3).reshape(b, c, l)


def from_inter_slice_order(t: torch.Tensor, num_slices: int) -> torch.Tensor:
    """inverse of to_inter_slice_order"""
    b, c, l = t.shape
    return t.reshape(b, c, l // num_slices, num_slices).transpose(2, 3).reshape(b, c, l)


class SSMDirection(nn.Module):
    def __init__(self, d_inner: int, d_state: int, d_conv: int, dt_rank: int, dt_min: float = 0.001,
                 dt_max: float = 0.1, dt_init_floor: float = 1e-4, conv_bias: bool = True):
        """
        The direction specific part of a Mamba-1 layer: causal depthwise conv1d, x_proj, dt_proj, A_log, D.
        Parameter names and initialisation as in mamba_ssm.modules.mamba_simple.Mamba.
        """
        super().__init__()
        self.d_inner, self.d_state, self.dt_rank = d_inner, d_state, dt_rank
        self.conv1d = nn.Conv1d(d_inner, d_inner, kernel_size=d_conv, groups=d_inner, padding=d_conv - 1,
                                bias=conv_bias)
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)

        # dt_proj: weight uniform with std dt_rank ** -0.5, bias = inverse softplus of dt ~ logU(dt_min, dt_max)
        dt_init_std = dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
                       ).clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.dt_proj.bias._no_reinit = True

        # S4D real initialisation
        A = torch.arange(1, d_state + 1, dtype=torch.float32)[None].repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(d_inner))
        self.D._no_weight_decay = True

    def forward(self, xz: torch.Tensor) -> torch.Tensor:
        """xz: (b, 2 * d_inner, l) in scan order -> y * silu(z): (b, d_inner, l) in scan order"""
        x, z = xz.chunk(2, dim=1)
        x = causal_conv1d_silu(x, self.conv1d.weight[:, 0], self.conv1d.bias)
        x_dbl = torch.matmul(self.x_proj.weight, x)  # (b, dt_rank + 2 * d_state, l)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=1)
        dt = torch.matmul(self.dt_proj.weight, dt)  # (b, d_inner, l), dt_proj.bias is added inside the scan
        A = -torch.exp(self.A_log.float())
        return selective_scan(x, dt, A, B.contiguous(), C.contiguous(), self.D.float(), z=z,
                              delta_bias=self.dt_proj.bias.float(), delta_softplus=True)


class TriOrientedMamba(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dt_rank="auto",
                 conv_bias: bool = True, bias: bool = False):
        """
        ToM: Mamba-1 that scans the token sequence in three orders (forward, backward, inter-slice). in_proj and
        out_proj are shared, every direction has its own SSMDirection. Outputs are mapped back and summed.
        """
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=bias)
        self.ssm_f = SSMDirection(self.d_inner, d_state, d_conv, dt_rank, conv_bias=conv_bias)
        self.ssm_b = SSMDirection(self.d_inner, d_state, d_conv, dt_rank, conv_bias=conv_bias)
        self.ssm_s = SSMDirection(self.d_inner, d_state, d_conv, dt_rank, conv_bias=conv_bias)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, hidden_states: torch.Tensor, num_slices: int) -> torch.Tensor:
        """hidden_states: (b, l, d_model), tokens of a volume with num_slices slices flattened in C order"""
        xz = torch.matmul(self.in_proj.weight, hidden_states.transpose(1, 2))  # (b, 2 * d_inner, l)
        if self.in_proj.bias is not None:
            xz = xz + self.in_proj.bias[:, None]
        y = self.ssm_f(xz)
        y = y + self.ssm_b(xz.flip(-1)).flip(-1)
        y = y + from_inter_slice_order(self.ssm_s(to_inter_slice_order(xz, num_slices)), num_slices)
        return self.out_proj(y.transpose(1, 2))


class MambaLayer(nn.Module):
    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        """x + ToM(LN(x)) over all voxels of a feature map (B, C, Z, Y, X), tokens in C order (X fastest)"""
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = TriOrientedMamba(dim, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x):
        b, c = x.shape[:2]
        assert c == self.dim, f"expected {self.dim} channels, got {c}"
        img_dims = x.shape[2:]
        # the selective scan is not stable in fp16: LayerNorm + ToM + residual run in fp32 even inside nnU-Net's
        # autocast. The output stays fp32, the next conv is cast by autocast again
        # (devices without autocast support, e.g. 'meta' for shape checks, get a dummy context)
        with torch.autocast(x.device.type, enabled=False) if torch.amp.is_autocast_available(x.device.type) \
                else dummy_context():
            x = x.float()
            x_flat = x.reshape(b, c, -1).transpose(1, 2)  # (b, n, c)
            out = self.mamba(self.norm(x_flat), num_slices=img_dims[0])
            return x + out.transpose(1, 2).reshape(b, c, *img_dims)


def _conv_norm_relu(channels: int, kernel_size: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(channels, channels, kernel_size, 1, kernel_size // 2),
                         nn.InstanceNorm3d(channels),
                         nn.ReLU(inplace=True))


class GSC(nn.Module):
    def __init__(self, channels: int):
        """
        Gated spatial convolution: x + fuse(branch1(x) + branch2(x)), branch1 = 2 x (conv3-IN-ReLU),
        branch2 = conv1-IN-ReLU, fuse = conv1-IN-ReLU
        """
        super().__init__()
        self.branch1 = nn.Sequential(_conv_norm_relu(channels, 3), _conv_norm_relu(channels, 3))
        self.branch2 = _conv_norm_relu(channels, 1)
        self.fuse = _conv_norm_relu(channels, 1)

    def forward(self, x):
        return self.fuse(self.branch1(x) + self.branch2(x)) + x


class MlpChannel(nn.Module):
    def __init__(self, dim: int, mlp_dim: int):
        super().__init__()
        self.fc1 = nn.Conv3d(dim, mlp_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv3d(mlp_dim, dim, 1)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class MambaEncoder(nn.Module):
    def __init__(self, in_chans: int = 1, dims: Sequence[int] = (48, 96, 192, 384),
                 depths: Sequence[int] = (2, 2, 2, 2), d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        assert len(dims) == len(depths)
        # stem (level 0) and the downsampling layers of levels 1..
        self.downsample_layers = nn.ModuleList([nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=2, padding=3)])
        for i in range(1, len(dims)):
            self.downsample_layers.append(nn.Sequential(nn.InstanceNorm3d(dims[i - 1]),
                                                        nn.Conv3d(dims[i - 1], dims[i], kernel_size=2, stride=2)))
        self.gscs = nn.ModuleList([GSC(d) for d in dims])
        self.stages = nn.ModuleList([
            nn.Sequential(*[MambaLayer(d, d_state=d_state, d_conv=d_conv, expand=expand) for _ in range(n)])
            for d, n in zip(dims, depths)])
        # level outputs
        self.norms = nn.ModuleList([nn.InstanceNorm3d(d) for d in dims])
        self.mlps = nn.ModuleList([MlpChannel(d, 2 * d) for d in dims])

    def forward(self, x) -> List[torch.Tensor]:
        outs = []
        for i in range(len(self.stages)):
            x = self.downsample_layers[i](x)
            x = self.gscs[i](x)
            x = self.stages[i](x)
            outs.append(self.mlps[i](self.norms[i](x)))
        return outs


class UnetResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        """MONAI UnetResBlock (stride 1, norm 'instance', LeakyReLU 0.01), MONAI's attribute names"""
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size, 1, kernel_size // 2, bias=False)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size, 1, kernel_size // 2, bias=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.norm1 = nn.InstanceNorm3d(out_channels)
        self.norm2 = nn.InstanceNorm3d(out_channels)
        self.downsample = in_channels != out_channels
        if self.downsample:
            self.conv3 = nn.Conv3d(in_channels, out_channels, 1, 1, 0, bias=False)
            self.norm3 = nn.InstanceNorm3d(out_channels)

    def forward(self, inp):
        residual = inp
        out = self.lrelu(self.norm1(self.conv1(inp)))
        out = self.norm2(self.conv2(out))
        if self.downsample:
            residual = self.norm3(self.conv3(residual))
        out += residual
        return self.lrelu(out)


class UnetrUpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, upsample_kernel_size: int = 2):
        """MONAI UnetrUpBlock (res_block=True): ConvTranspose3d (no bias), concat skip, UnetResBlock"""
        super().__init__()
        self.transp_conv = nn.ConvTranspose3d(in_channels, out_channels, upsample_kernel_size,
                                              stride=upsample_kernel_size, bias=False)
        self.conv_block = UnetResBlock(out_channels + out_channels, out_channels, kernel_size)

    def forward(self, inp, skip):
        out = self.transp_conv(inp)
        out = torch.cat((out, skip), dim=1)
        return self.conv_block(out)


class SegMamba(nn.Module):
    def __init__(self, in_chans: int = 1, out_chans: int = 3, depths: Sequence[int] = (2, 2, 2, 2),
                 feat_size: Sequence[int] = (48, 96, 192, 384), hidden_size: int = 768, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2):
        super().__init__()
        assert len(feat_size) == 4 and len(depths) == 4, "the UNETR decoder is built for 4 encoder levels"
        self.in_chans, self.out_chans = in_chans, out_chans
        self.feat_size = tuple(feat_size)
        self.mamba_encoder = MambaEncoder(in_chans, feat_size, depths, d_state=d_state, d_conv=d_conv, expand=expand)

        # MONAI UnetrBasicBlock(res_block=True) is a plain UnetResBlock
        self.encoder1 = UnetResBlock(in_chans, feat_size[0])
        self.encoder2 = UnetResBlock(feat_size[0], feat_size[1])
        self.encoder3 = UnetResBlock(feat_size[1], feat_size[2])
        self.encoder4 = UnetResBlock(feat_size[2], feat_size[3])
        self.encoder5 = UnetResBlock(feat_size[3], hidden_size)

        self.decoder5 = UnetrUpBlock(hidden_size, feat_size[3])
        self.decoder4 = UnetrUpBlock(feat_size[3], feat_size[2])
        self.decoder3 = UnetrUpBlock(feat_size[2], feat_size[1])
        self.decoder2 = UnetrUpBlock(feat_size[1], feat_size[0])
        self.decoder1 = UnetResBlock(feat_size[0], feat_size[0])
        # MONAI UnetOutBlock: 1x1 conv with bias
        self.out = nn.Conv3d(feat_size[0], out_chans, 1)

    @staticmethod
    def compute_level_shapes(input_size: Sequence[int], num_levels: int = 4) -> List[Tuple[int, ...]]:
        """spatial shapes of the encoder levels (stem k7 s2 p3, then k2 s2 convs)"""
        shape = tuple((s + 2 * 3 - 7) // 2 + 1 for s in input_size)
        shapes = [shape]
        for _ in range(1, num_levels):
            shape = tuple(s // 2 for s in shape)
            shapes.append(shape)
        return shapes

    def forward(self, x_in):
        # the stem and 3 stride 2 convs need sizes divisible by 16, otherwise the skips do not line up
        assert all(s % 16 == 0 for s in x_in.shape[2:]), f"input size {tuple(x_in.shape[2:])} must be divisible by 16"
        outs = self.mamba_encoder(x_in)
        enc1 = self.encoder1(x_in)
        enc2 = self.encoder2(outs[0])
        enc3 = self.encoder3(outs[1])
        enc4 = self.encoder4(outs[2])
        enc_hidden = self.encoder5(outs[3])
        dec3 = self.decoder5(enc_hidden, enc4)
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        return self.out(self.decoder1(dec0))
