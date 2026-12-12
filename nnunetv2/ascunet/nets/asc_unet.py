"""
ASC-UNet: an nnU-Net PlainConvUNet extended with a low-resolution context branch and a lesion attention module.

- CNN: the full resolution patch (128^3, 1.0 x 0.78 x 0.78 mm on KiTS23). PlainConvEncoder + UNetDecoder of
  dynamic_network_architectures built from the plans. The attribute names (encoder / decoder) and therefore all
  state_dict keys of PlainConvUNet are kept, only the forward is custom.
- Context branch (Mamba): a 96^3 low resolution context (4 x 3.125 x 3.125 mm, channels [context image, valid mask])
  centred on the patch. Conv stem (stride 2) -> Fc (64, 48^3) -> SCM, 2 bidirectional Mamba blocks (block 1 scans with
  z fastest, block 2 with x fastest, fp32). A 1x1 auxiliary head on Fc predicts the 3 regions at 48^3 (the loss is
  computed in the trainer). The patch covers the central block of Fc ([16, 32)^3 for 128^3 / 96^3); this block is
  added to encoder stage 3 (16^3) and, upsampled, to encoder stage 2 (32^3) through zero initialised
  LayerNorm + Linear projections.
- HSLA (Transformer) at decoder stage D2 (32^3, C=128). The decoder's 16^3 head gives a hierarchical prior
  [Pk, Pm, Pt] (detached). The top K lesion tokens (Pm) and the top K parenchyma tokens (Pk * (1 - Pm)) of D2 form a
  token set S (+ Fourier position, role and prior embeddings) that is mixed by 2 pre-LN self-attention layers. All D2
  tokens then read out from S with one cross-attention layer:
  D2 = D2 + alpha * Pm * W_o(CrossAttn(LN(D2) + PE, S)), alpha zero initialised.

With the injection projections and alpha at zero the network computes exactly the PlainConvUNet output.

Ablation switches: use_ctx (context branch), use_hsla, ctx_mixer in {'mamba', 'convpyr'} (SCM replaced by a global
depthwise-separable conv pyramid with about the same parameter count), hsla_mixer in {'attn', 'mamba'} (self-attention
on S replaced by 2 bidirectional Mamba blocks over S sorted by flat voxel index), hsla_k.

Implementation notes:
- Mamba is the official mamba_ssm Mamba-1 (nnunetv2.ascunet.mamba_utils). Mamba blocks run in fp32 with autocast
  disabled; everything else follows nnU-Net's fp16 autocast. The auxiliary head runs in fp32.
- the context stream is only computed if a context tensor is given. forward(x) (ctx=None) skips the injection.
- the central block offset is derived from the shapes (Fc shape and the encoder stage shapes). Any patch / context
  crop size works as long as the crop is centred on the patch and covers it: with F = 4 and the stride 2 stem the patch
  spans patch / 8 Fc voxels, which is the resolution of encoder stage 3.
- context input channels = input_channels + 1 ([context image channels, valid mask], see
  nnunetv2.ascunet.data.context.crop_context).
- fixed shapes only (top-k, gather, SDPA over all D2 tokens): no data dependent shapes, no per-sample loops.
- build with build_ascunet_from_plans (He init, then reset_zero_init).
- the 16^3 prior head is the decoder's deep supervision head. It is only trained through the deep supervision loss
  (HSLA uses it detached), so train with deep supervision enabled (nnU-Net default). Prior channels follow the regions
  of dataset.json: [kidney, masses, tumor] = [Pk, Pm, Pt].
- alignment: the k3 s2 p1 stem centres Fc voxel i on crop voxel 2i, like nnU-Net's own stride 2 convs. The remaining
  offset between an injected voxel and the encoder voxel is at most 4.5 fullres voxels (about one context voxel) and
  comes from the crop convention.
- the stage 2 injection upsamples the 16^3 block itself, so trilinear interpolation clamps at the block border.
- ctx_mixer='convpyr': the last conv of every residual branch is zero initialised (reset_zero_init), so the pyramid
  starts as the identity, like the SCM blocks almost do.
- HSLA: Fourier features sin/cos(pi * 2^k * p), k = 0..3, p = voxel centres of the D2 grid normalised to [-1, 1]
  (patch relative, 24 features -> Linear); role embedding trunc normal (std 0.02); keys / values of the read-out get
  their own LayerNorm; Linear layers keep PyTorch's default init.
- cost at 128^3 / 96^3 (batch 1 forward, 2 * MAC): PlainConvUNet 954.7 GFLOPs, ASC-UNet 1118.1 GFLOPs; 31.79 M
  parameters (+0.59 M).
"""
import math
import pydoc
from typing import Union, Type, List, Tuple

import torch
import torch.nn.functional as F
from dynamic_network_architectures.architectures.abstract_arch import AbstractDynamicNetworkArchitectures
from dynamic_network_architectures.building_blocks.helper import convert_conv_op_to_dim
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder
from dynamic_network_architectures.initialization.weight_init import InitWeights_He
from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd

from nnunetv2.ascunet import mamba_utils
from nnunetv2.utilities.helpers import dummy_context


def fp32_context(device_type: str):
    """
    Disables autocast (fp32 island inside nnU-Net's fp16 autocast). Devices without autocast support (e.g. 'meta',
    used for FLOP counting) get a dummy context.
    """
    if torch.amp.is_autocast_available(device_type):
        return torch.autocast(device_type, enabled=False)
    return dummy_context()


class BiMambaBlock(nn.Module):
    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        """
        Bidirectional Mamba block on a token sequence (B, L, C):
        t + 0.5 * (M(LN(t)) + flip(M(flip(LN(t)))))
        ONE Mamba is shared by both directions; the two directions are stacked on the batch dimension.
        The caller is responsible for fp32 (see ContextMambaMixer / HSLA).
        """
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mamba = mamba_utils.get_mamba_cls()(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, t):
        b = t.shape[0]
        h = self.norm(t)
        y = self.mamba(torch.cat((h, h.flip(1)), 0))
        return t + 0.5 * (y[:b] + y[b:].flip(1))


class ContextMambaMixer(nn.Module):
    # permutations of (B, C, Z, Y, X) that bring the fastest scan axis last (channels go to the end).
    # block 1: tokens ordered (x, y, z) -> z fastest. block 2: tokens ordered (z, y, x) -> x fastest
    scan_orders = ((0, 4, 3, 2, 1), (0, 2, 3, 4, 1))

    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        """
        SCM: 2 bidirectional Mamba blocks over all voxels of the context feature map, one scan order per block.
        Runs in fp32 with autocast disabled (the selective scan is not stable in fp16); returns fp32.
        """
        super().__init__()
        self.blocks = nn.ModuleList([BiMambaBlock(dim, d_state, d_conv, expand) for _ in self.scan_orders])

    @torch.compiler.disable
    def forward(self, x):
        with fp32_context(x.device.type):
            x = x.float()
            for block, order in zip(self.blocks, self.scan_orders):
                inverse_order = [order.index(i) for i in range(len(order))]
                t = x.permute(*order)
                permuted_shape = t.shape
                t = block(t.reshape(permuted_shape[0], -1, permuted_shape[-1]))
                x = t.view(permuted_shape).permute(*inverse_order)
        return x.contiguous()


class ContextConvPyramid(nn.Module):
    def __init__(self, dim: int, conv_op: Type[_ConvNd], norm_op: Union[None, Type[nn.Module]], norm_op_kwargs: dict,
                 nonlin: Union[None, Type[nn.Module]], nonlin_kwargs: dict, n_levels: int = 3, expansion: int = 3):
        """
        ctx_mixer='convpyr': global receptive field without Mamba, about the parameter count of 2 SCM
        blocks (~63.6k vs ~65.5k for C=64).
        1) ConvNeXt style block at the context resolution (DW3 - norm - PW 1:expansion - nonlin - PW), residual
        2) n_levels stride 2 depthwise-separable downsampling blocks (DW3 s2 - PW - norm - nonlin): 48 -> 24 -> 12 -> 6
        3) coarsest level: residual DW3 block + global average pooling branch (PW)
        4) top-down: PW, trilinear upsampling and add, level by level back to 48^3
        reset_zero_init zeroes the last conv of every residual branch (local, global_proj, up), so that the pyramid
        starts as the identity, like the SCM blocks almost do (with He init everywhere it would scale Fc up ~6x)
        """
        super().__init__()
        norm_op_kwargs = {} if norm_op_kwargs is None else norm_op_kwargs
        nonlin_kwargs = {} if nonlin_kwargs is None else nonlin_kwargs

        def dw(stride=1):
            return conv_op(dim, dim, 3, stride, 1, groups=dim, bias=True)

        def pw(c_in=dim, c_out=dim):
            return conv_op(c_in, c_out, 1, 1, 0, bias=True)

        # None -> no norm / nonlin, as in nnU-Net's ConvDropoutNormReLU (Identity keeps the Sequential indices)
        def norm():
            return nn.Identity() if norm_op is None else norm_op(dim, **norm_op_kwargs)

        def act():
            return nn.Identity() if nonlin is None else nonlin(**nonlin_kwargs)

        self.local = nn.Sequential(dw(), norm(), pw(dim, expansion * dim), act(), pw(expansion * dim, dim))
        self.down = nn.ModuleList([nn.Sequential(dw(2), pw(), norm(), act()) for _ in range(n_levels)])
        self.coarse = nn.Sequential(dw(), norm(), act())
        self.global_proj = pw()
        # PW before upsampling (both are linear, so this is the same as PW after upsampling, just cheaper)
        self.up = nn.ModuleList([pw() for _ in range(n_levels)])

    def reset_zero_init(self):
        for m in (self.local[-1], self.global_proj, *self.up):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = x + self.local(x)
        feats = [x]
        for d in self.down:
            feats.append(d(feats[-1]))
        y = feats[-1]
        spatial_dims = tuple(range(2, y.ndim))
        y = y + self.coarse(y) + self.global_proj(y.mean(dim=spatial_dims, keepdim=True))
        for level in range(len(self.up) - 1, -1, -1):
            y = feats[level] + F.interpolate(self.up[level](y), size=feats[level].shape[2:], mode='trilinear',
                                             align_corners=False)
        return y


class CtxInject(nn.Module):
    def __init__(self, ctx_dim: int, out_dim: int):
        """
        e + Proj(LN(f)) with f the context features at the resolution of e. Proj is a Linear (not a conv, so
        InitWeights_He leaves it alone) and is zero initialised by ASCUNet.reset_zero_init.
        """
        super().__init__()
        self.norm = nn.LayerNorm(ctx_dim)
        self.proj = nn.Linear(ctx_dim, out_dim)

    def forward(self, e, f):
        assert e.shape[2:] == f.shape[2:], f"context block {f.shape[2:]} does not match the feature map {e.shape[2:]}"
        f = self.proj(self.norm(f.movedim(1, -1))).movedim(-1, 1)
        return e + f.to(e.dtype)


class FourierPosEnc(nn.Module):
    def __init__(self, dim: int, n_freqs: int = 4, n_spatial_dims: int = 3):
        """
        Linear of the Fourier features sin/cos(pi * 2^k * p), k = 0..n_freqs-1, of the voxel centre coordinates p
        normalised to [-1, 1] per axis (z, y, x).
        """
        super().__init__()
        self.register_buffer('freqs', math.pi * 2.0 ** torch.arange(n_freqs, dtype=torch.float32), persistent=False)
        self.proj = nn.Linear(2 * n_freqs * n_spatial_dims, dim)

    def forward(self, spatial_shape):
        """returns (N, dim) for the flattened grid (C order, last axis fastest)"""
        axes = [(torch.arange(n, device=self.freqs.device, dtype=torch.float32) + 0.5) / n * 2 - 1
                for n in spatial_shape]
        pos = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).reshape(-1, len(spatial_shape))  # (N, 3)
        ang = (pos[:, :, None] * self.freqs).flatten(1)  # (N, 3 * n_freqs)
        return self.proj(torch.cat((ang.sin(), ang.cos()), 1))


class SelfAttentionLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: int = 2):
        """pre-LN transformer layer: s + Attn(LN(s)); s + MLP(LN(s)). SDPA (flash / mem-efficient on GPU)"""
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))

    def forward(self, s):
        b, l, c = s.shape
        q, k, v = self.qkv(self.norm1(s)).view(b, l, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        s = s + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, l, c))
        return s + self.mlp(self.norm2(s))


class HSLA(nn.Module):
    def __init__(self, dim: int, num_prior_channels: int = 3, k: int = 2048, mixer: str = 'attn', num_heads: int = 4,
                 mlp_ratio: int = 2, n_layers: int = 2, n_freqs: int = 4):
        """
        Hierarchical (HEC) selected lesion attention at one decoder stage.
        prior channels are the nnU-Net regions [kidney, masses, tumor] = [Pk, Pm, Pt].
        """
        super().__init__()
        assert mixer in ('attn', 'mamba'), f"unknown hsla_mixer {mixer}"
        assert dim % num_heads == 0
        self.k = k
        self.mixer_type = mixer
        self.num_heads = num_heads
        # key set S
        self.key_norm = nn.LayerNorm(dim)
        self.pos_enc = FourierPosEnc(dim, n_freqs)  # shared by keys and queries
        self.role_emb = nn.Parameter(torch.zeros(2, dim))  # 0: lesion token, 1: parenchyma token
        nn.init.trunc_normal_(self.role_emb, std=0.02)
        self.prior_proj = nn.Linear(num_prior_channels, dim)
        if mixer == 'attn':
            self.mixer = nn.ModuleList([SelfAttentionLayer(dim, num_heads, mlp_ratio) for _ in range(n_layers)])
        else:
            self.mixer = nn.ModuleList([BiMambaBlock(dim) for _ in range(n_layers)])
        # read-out: every token queries S
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)  # W_o
        self.alpha = nn.Parameter(torch.zeros(dim))  # zero init -> HSLA starts as identity

    def select_keys(self, prior):
        """
        prior: (B, 3, *spatial) -> flat voxel indices (B, 2K): top K lesion tokens (Pm), then top K parenchyma tokens
        (Pk * (1 - Pm)). The two sets may overlap when there are few candidates; duplicates are harmless.
        """
        p = prior.flatten(2)
        pk, pm = p[:, 0], p[:, 1]
        k = min(self.k, p.shape[-1])
        idx_lesion = torch.topk(pm, k, dim=1, sorted=False).indices
        idx_parenchyma = torch.topk(pk * (1 - pm), k, dim=1, sorted=False).indices
        return torch.cat((idx_lesion, idx_parenchyma), 1)

    def forward(self, x, prior):
        """
        x: decoder features (B, C, *spatial); prior: (B, 3, *spatial) sigmoid probabilities at the same resolution,
        already detached
        """
        b, c = x.shape[:2]
        spatial_shape = x.shape[2:]
        tokens = x.flatten(2).transpose(1, 2)  # (B, N, C)
        prior_tokens = prior.flatten(2).transpose(1, 2)  # (B, N, 3)
        pe = self.pos_enc(spatial_shape)  # (N, C)

        idx = self.select_keys(prior)  # (B, 2K)
        k = idx.shape[1] // 2
        if self.mixer_type == 'mamba':
            # Mamba needs an order: sort S by flat voxel index (the read-out is permutation invariant w.r.t. S)
            idx_sorted, order = torch.sort(idx, dim=1)
            role = torch.arange(2, device=idx.device).repeat_interleave(k)[order]  # (B, 2K)
            idx = idx_sorted
        else:
            role = torch.arange(2, device=idx.device).repeat_interleave(k)[None].expand(b, -1)
        s = torch.gather(tokens, 1, idx[..., None].expand(-1, -1, c))
        s = self.key_norm(s) + pe[idx] + self.role_emb[role] + \
            self.prior_proj(torch.gather(prior_tokens, 1, idx[..., None].expand(-1, -1, prior_tokens.shape[-1])))

        if self.mixer_type == 'mamba':
            with fp32_context(s.device.type):
                s = s.float()
                for layer in self.mixer:
                    s = layer(s)
        else:
            for layer in self.mixer:
                s = layer(s)

        # read-out: all N tokens query the 2K keys (4 heads)
        n = tokens.shape[1]
        h = self.num_heads
        q = self.q(self.q_norm(tokens) + pe).view(b, n, h, c // h).transpose(1, 2)
        key, value = self.kv(self.kv_norm(s)).view(b, 2 * k, 2, h, c // h).permute(2, 0, 3, 1, 4)
        o = self.out(F.scaled_dot_product_attention(q, key, value).transpose(1, 2).reshape(b, n, c))
        # gate: lesion prior Pm and the zero initialised per-channel scale alpha
        o = o * (prior_tokens[:, :, 1:2] * self.alpha).to(o.dtype)
        return x + o.transpose(1, 2).reshape(b, c, *spatial_shape).to(x.dtype)


class ASCUNet(AbstractDynamicNetworkArchitectures):
    # context stem: Conv3d(2->32, k3, s2) - Conv3d(32->64, k3) - Conv3d(64->64, k3), each followed by norm + nonlin
    ctx_stem_features = (32, 64, 64)
    ctx_stem_stride = 2
    # encoder stages that receive the context (the deeper one must be the resolution of the central block) and the
    # encoder stage whose resolution HSLA operates on (decoder output D2)
    ctx_inject_stages = (2, 3)
    hsla_stage = 2

    def __init__(self,
                 input_channels: int,
                 n_stages: int,
                 features_per_stage: Union[int, List[int], Tuple[int, ...]],
                 conv_op: Type[_ConvNd],
                 kernel_sizes: Union[int, List[int], Tuple[int, ...]],
                 strides: Union[int, List[int], Tuple[int, ...]],
                 n_conv_per_stage: Union[int, List[int], Tuple[int, ...]],
                 num_classes: int,
                 n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
                 conv_bias: bool = False,
                 norm_op: Union[None, Type[nn.Module]] = None,
                 norm_op_kwargs: dict = None,
                 dropout_op: Union[None, Type[_DropoutNd]] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Union[None, Type[torch.nn.Module]] = None,
                 nonlin_kwargs: dict = None,
                 deep_supervision: bool = False,
                 use_ctx: bool = True,
                 use_hsla: bool = True,
                 ctx_mixer: str = 'mamba',
                 hsla_mixer: str = 'attn',
                 hsla_k: int = 2048
                 ):
        """
        Same arguments as PlainConvUNet (plans' arch_kwargs) plus the ASC-UNet switches. forward(x, ctx, return_aux)
        """
        super().__init__()
        assert conv_op == nn.Conv3d, "ASC-UNet is 3D only"
        assert n_stages >= max(self.ctx_inject_stages) + 2, "need at least two stages below the injection stages"
        assert ctx_mixer in ('mamba', 'convpyr'), f"unknown ctx_mixer {ctx_mixer}"
        assert hsla_mixer in ('attn', 'mamba'), f"unknown hsla_mixer {hsla_mixer}"

        self.key_to_encoder = "encoder.stages"
        self.key_to_stem = "encoder.stages.0"
        self.keys_to_in_proj = (
            "encoder.stages.0.0.convs.0.all_modules.0",
            "encoder.stages.0.0.convs.0.conv",
        )

        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)
        assert len(n_conv_per_stage) == n_stages
        assert len(n_conv_per_stage_decoder) == (n_stages - 1)

        # CNN, identical to PlainConvUNet
        self.encoder = PlainConvEncoder(input_channels, n_stages, features_per_stage, conv_op, kernel_sizes, strides,
                                        n_conv_per_stage, conv_bias, norm_op, norm_op_kwargs, dropout_op,
                                        dropout_op_kwargs, nonlin, nonlin_kwargs, return_skips=True)
        self.decoder = UNetDecoder(self.encoder, num_classes, n_conv_per_stage_decoder, deep_supervision)

        self.use_ctx = use_ctx
        self.use_hsla = use_hsla
        self.ctx_mixer_type = ctx_mixer
        self.hsla_mixer_type = hsla_mixer
        self.hsla_k = hsla_k
        features = self.encoder.output_channels

        # context branch. Input: [context image channels, valid mask]
        self.ctx_input_channels = input_channels + 1
        if use_ctx:
            ctx_dim = self.ctx_stem_features[-1]
            self.ctx_stem = StackedConvBlocks(len(self.ctx_stem_features), conv_op, self.ctx_input_channels,
                                              list(self.ctx_stem_features), 3, self.ctx_stem_stride, conv_bias,
                                              norm_op, norm_op_kwargs, dropout_op, dropout_op_kwargs, nonlin,
                                              nonlin_kwargs)
            if ctx_mixer == 'mamba':
                self.ctx_mixer = ContextMambaMixer(ctx_dim, d_state=16, d_conv=4, expand=2)
            else:
                self.ctx_mixer = ContextConvPyramid(ctx_dim, conv_op, norm_op, norm_op_kwargs, nonlin, nonlin_kwargs)
            self.ctx_aux = conv_op(ctx_dim, num_classes, 1, 1, 0, bias=True)
            self.ctx_inject = nn.ModuleList([CtxInject(ctx_dim, features[s]) for s in self.ctx_inject_stages])
        else:
            self.ctx_stem = self.ctx_mixer = self.ctx_aux = self.ctx_inject = None

        # HSLA at the decoder stage that outputs the resolution of encoder stage hsla_stage. Its prior comes from the
        # seg head of the decoder stage below
        self.hsla_decoder_stage = n_stages - 2 - self.hsla_stage
        self.prior_decoder_stage = self.hsla_decoder_stage - 1
        if use_hsla:
            self.hsla = HSLA(features[self.hsla_stage], num_classes, hsla_k, hsla_mixer)
        else:
            self.hsla = None

        self.reset_zero_init()

    def reset_zero_init(self):
        """
        zero init of the context injections and of HSLA's alpha: the network starts as a PlainConvUNet. Also zeroes the
        residual branch ends of the conv pyramid (ctx_mixer='convpyr'). Call after InitWeights_He
        """
        if isinstance(self.ctx_mixer, ContextConvPyramid):
            self.ctx_mixer.reset_zero_init()
        if self.ctx_inject is not None:
            for m in self.ctx_inject:
                nn.init.zeros_(m.proj.weight)
                nn.init.zeros_(m.proj.bias)
        if self.hsla is not None:
            nn.init.zeros_(self.hsla.alpha)

    def _encoder_stage_shapes(self, spatial_shape):
        # 'same' padded convs: output = ceil(input / stride)
        shapes = []
        for st in self.encoder.strides:
            spatial_shape = [(i + j - 1) // j for i, j in zip(spatial_shape, st)]
            shapes.append(spatial_shape)
        return shapes

    def _context_features(self, ctx, x_spatial_shape):
        """
        ctx: (B, C_in + 1, *ctx_spatial). Returns the context features for every injection stage and the aux logits
        (fp32)
        """
        fc = self.ctx_mixer(self.ctx_stem(ctx))
        with fp32_context(fc.device.type):
            ctx_logits = self.ctx_aux(fc.float())

        # the patch covers the central block of Fc. Its size is the resolution of the deepest injection stage
        stage_shapes = self._encoder_stage_shapes(x_spatial_shape)
        block_shape = stage_shapes[self.ctx_inject_stages[-1]]
        assert all(i >= j for i, j in zip(fc.shape[2:], block_shape)), \
            f"context feature map {fc.shape[2:]} smaller than the central block {block_shape}"
        lb = [(i - j) // 2 for i, j in zip(fc.shape[2:], block_shape)]
        f_center = fc[(slice(None), slice(None)) + tuple(slice(l, l + s) for l, s in zip(lb, block_shape))]

        ctx_feats = []
        for s in self.ctx_inject_stages:
            if list(stage_shapes[s]) == list(block_shape):
                ctx_feats.append(f_center)
            else:
                ctx_feats.append(F.interpolate(f_center, size=stage_shapes[s], mode='trilinear', align_corners=False))
        return ctx_feats, ctx_logits

    def forward(self, x, ctx=None, return_aux: bool = False):
        """
        x: (B, C_in, *patch); ctx: (B, C_in + 1, *ctx_spatial) or None (skips the context injection).
        Returns the nnU-Net output (list, highest resolution first, if decoder.deep_supervision, else a tensor) or,
        with return_aux, (output, ctx_logits) where ctx_logits is (B, num_classes, *ctx_spatial / 2) fp32 or None.
        """
        with_ctx = self.use_ctx and ctx is not None
        ctx_logits = None
        if with_ctx:
            ctx_feats, ctx_logits = self._context_features(ctx, x.shape[2:])

        # encoder (same as PlainConvEncoder.forward + injections). An injected stage output is used as skip and as
        # input of the next stage
        skips = []
        for s, stage in enumerate(self.encoder.stages):
            x = stage(x)
            if with_ctx and s in self.ctx_inject_stages:
                i = self.ctx_inject_stages.index(s)
                x = self.ctx_inject[i](x, ctx_feats[i])
            skips.append(x)

        # decoder (same as UNetDecoder.forward + HSLA). The prior head (16^3) is computed even without deep supervision
        dec = self.decoder
        lres_input = skips[-1]
        seg_outputs = []
        prior_logits = None
        for s in range(len(dec.stages)):
            x = dec.transpconvs[s](lres_input)
            x = torch.cat((x, skips[-(s + 2)]), 1)
            x = dec.stages[s](x)
            if self.hsla is not None and s == self.hsla_decoder_stage:
                prior = F.interpolate(torch.sigmoid(prior_logits.detach().float()), size=x.shape[2:],
                                      mode='trilinear', align_corners=False)
                x = self.hsla(x, prior)
            seg = None
            if self.hsla is not None and s == self.prior_decoder_stage:
                seg = prior_logits = dec.seg_layers[s](x)
            if dec.deep_supervision:
                seg_outputs.append(dec.seg_layers[s](x) if seg is None else seg)
            elif s == (len(dec.stages) - 1):
                seg_outputs.append(dec.seg_layers[-1](x))
            lres_input = x

        # invert seg outputs so that the largest segmentation prediction is returned first
        seg_outputs = seg_outputs[::-1]
        r = seg_outputs if dec.deep_supervision else seg_outputs[0]
        if return_aux:
            return r, ctx_logits
        return r

    def compute_conv_feature_map_size(self, input_size):
        """CNN part only (same as PlainConvUNet); used by nnU-Net's planners, not at training time"""
        assert len(input_size) == convert_conv_op_to_dim(self.encoder.conv_op)
        return self.encoder.compute_conv_feature_map_size(input_size) + \
            self.decoder.compute_conv_feature_map_size(input_size)

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)


def build_ascunet_from_plans(arch_init_kwargs: dict,
                              arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                              num_input_channels: int,
                              num_output_channels: int,
                              enable_deep_supervision: bool = True,
                              **ts_cfg) -> ASCUNet:
    """
    Builds ASCUNet from the plans' arch_kwargs (PlainConvUNet plans) like get_network_from_plans does, then
    InitWeights_He(1e-2) on all convs and zero init of the injection projections and alpha (reset_zero_init).
    Use this instead of get_network_from_plans: network.apply(network.initialize) alone would He-initialise the
    zeroed branch ends of the conv pyramid (the Linear injections and alpha are not touched by InitWeights_He).
    ts_cfg: use_ctx, use_hsla, ctx_mixer, hsla_mixer, hsla_k
    """
    architecture_kwargs = dict(**arch_init_kwargs)
    for ri in arch_init_kwargs_req_import:
        if architecture_kwargs[ri] is not None:
            architecture_kwargs[ri] = pydoc.locate(architecture_kwargs[ri])
    architecture_kwargs['deep_supervision'] = enable_deep_supervision
    network = ASCUNet(input_channels=num_input_channels, num_classes=num_output_channels,
                           **architecture_kwargs, **ts_cfg)
    network.apply(InitWeights_He(1e-2))
    network.reset_zero_init()
    return network
