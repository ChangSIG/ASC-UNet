import itertools

import numpy as np
import torch
import torch.nn.functional as F
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform

from nnunetv2.ascunet.data.context import crop_context, crop_context_target, get_context_bbox, make_context, \
    make_context_target
from nnunetv2.ascunet.data.loader import SyncedMirrorTransform

REGIONS = [[1, 2, 3], [2, 3], [2]]


def ref_pool(arr: np.ndarray, f: int, mode: str) -> np.ndarray:
    """(c, z, y, x) -> block means over f^3, padding at the upper end ('edge' or 'constant')"""
    a = np.pad(arr, [(0, 0)] + [(0, (-s) % f) for s in arr.shape[1:]], mode=mode)
    c, z, y, x = a.shape
    return a.reshape(c, z // f, f, y // f, f, x // f, f).mean(axis=(2, 4, 6))


def ref_crop(ctx: np.ndarray, center, size=96, f=4):
    """crop with explicit index arrays and kc = floor((c - 1.5) / 4 + 0.5)"""
    idx, valid = [], []
    for c, n in zip(center, ctx.shape[1:]):
        kc = int(np.floor((c - 1.5) / f + 0.5))
        i = np.arange(kc - size // 2, kc + size // 2)
        valid.append((i >= 0) & (i < n))
        idx.append(np.clip(i, 0, n - 1))
    v = valid[0][:, None, None] & valid[1][None, :, None] & valid[2][None, None, :]
    img = ctx[(slice(None), *np.ix_(*idx))] * v[None]
    return np.concatenate((img, v[None]), 0).astype(np.float32)


def smooth_volume(shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    coarse = torch.randn((1, 1, *[max(2, s // 8) for s in shape]), generator=g)
    return F.interpolate(coarse, size=shape, mode='trilinear', align_corners=False)[0].float()


def test_make_context():
    torch.manual_seed(0)
    img = torch.randn(1, 13, 10, 9)
    ctx_a = make_context(img, slab_size=4)
    ctx_b = make_context(img.numpy())
    assert ctx_a.dtype == torch.float16 and tuple(ctx_a.shape) == (1, 4, 3, 3)
    assert torch.equal(ctx_a, ctx_b), 'slab processing changes the result'
    ref = ref_pool(img.numpy().astype(np.float64), 4, 'edge')
    assert np.abs(ctx_a.float().numpy() - ref).max() < 2e-3

    seg = torch.randint(-1, 4, (1, 13, 10, 9), dtype=torch.int16)
    t_a = make_context_target(seg, REGIONS, slab_size=4)
    t_b = make_context_target(seg.numpy(), REGIONS)
    assert t_a.dtype == torch.uint8 and tuple(t_a.shape) == (3, 4, 3, 3)
    assert torch.equal(t_a, t_b)
    ref_t = np.stack([np.round(ref_pool(np.isin(seg.numpy(), r).astype(np.float32), 4, 'constant') * 255)
                      .astype(np.uint8)[0] for r in REGIONS])
    assert np.array_equal(t_a.numpy(), ref_t)


def test_crop_convention():
    # kc = floor((c - 1.5) / 4 + 0.5) equals c // 4 for integer c (also negative)
    for c in range(-300, 300):
        assert get_context_bbox([c])[0][0] + 48 == c // 4
    assert get_context_bbox([64, 0, -5]) == [[-32, 64], [-48, 48], [-50, 46]]
    ctx = torch.randn(1, 30, 41, 22).half()
    for center in [(64, 64, 64), (0, 0, 0), (117, 163, 87), (-200, 50, 400), (1000, 1000, 1000)]:
        a = crop_context(ctx, center)
        b = crop_context(ctx.numpy(), center)
        assert a.dtype == torch.float32 and b.dtype == np.float32 and tuple(a.shape) == (2, 96, 96, 96)
        assert np.array_equal(a.numpy(), b) and np.array_equal(b, ref_crop(ctx.float().numpy(), center)), center
    seg = torch.randint(0, 256, (3, 30, 41, 22), dtype=torch.uint8)
    t = crop_context_target(seg.numpy(), (117, 163, 87))
    r = ref_crop(seg.numpy().astype(np.float64) / 255., (117, 163, 87))[:3]
    assert t.dtype == np.float32 and t.shape == (3, 96, 96, 96) and np.abs(t - r).max() < 1e-6


def test_patch_and_context_are_aligned():
    """a 128^3 patch pooled by 4 matches the central 32^3 block of the 96^3 context crop"""
    vol = smooth_volume((160, 160, 160))
    patch = vol[:, 16:144, 16:144, 16:144]
    ctx = crop_context(make_context(vol), (80, 80, 80))
    diff = (F.avg_pool3d(patch[None], 4)[0] - ctx[:1, 32:64, 32:64, 32:64]).abs().max().item()
    assert diff < 2e-3, diff


def test_synced_mirror():
    torch.manual_seed(0)
    t = SyncedMirrorTransform(allowed_axes=(0, 1, 2))
    seen = set()
    for _ in range(200):
        d = {'image': torch.randn(1, 8, 10, 12), 'segmentation': torch.randint(0, 4, (1, 8, 10, 12)),
             'context': torch.randn(2, 6, 7, 8), 'ctx_target': torch.rand(3, 6, 7, 8)}
        orig = {k: v.clone() for k, v in d.items()}
        params = t.get_parameters(**d)
        out = t.apply(d, **params)
        axes = [a + 1 for a in params['axes']]
        seen.add(tuple(params['axes']))
        for k in orig:
            assert torch.equal(out[k], torch.flip(orig[k], axes) if axes else orig[k]), k
    assert len(seen) == 8, seen
    # without context keys it behaves like MirrorTransform
    d = {'image': torch.randn(1, 4, 4, 4)}
    assert torch.equal(t.apply(dict(d), axes=[0, 2])['image'],
                       MirrorTransform((0, 1, 2)).apply(dict(d), axes=[0, 2])['image'])
    # patch and context flipped about their own centres stay aligned
    vol = smooth_volume((160, 160, 160))
    patch = vol[:, 16:144, 16:144, 16:144]
    ctx = crop_context(make_context(vol), (80, 80, 80))
    for n in range(4):
        for axes in itertools.combinations((0, 1, 2), n):
            d = t.apply({'image': patch.clone(), 'context': ctx.clone()}, axes=list(axes))
            diff = (F.avg_pool3d(d['image'][None], 4)[0] - d['context'][:1, 32:64, 32:64, 32:64]).abs().max()
            assert diff < 2e-3, (axes, diff)
