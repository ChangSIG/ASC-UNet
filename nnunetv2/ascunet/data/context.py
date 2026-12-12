"""
Low-resolution context of ASC-UNet.

Context volume (offline, and again at inference from the same function):
- the 3d_fullres preprocessed image is average pooled by the integer factor CONTEXT_FACTOR (4) in every axis
  (KiTS23: 4.0 x 3.125 x 3.125 mm). Context voxel k covers the fullres voxels [4k, 4k + 4), so its center sits at the
  fullres coordinate 4k + 1.5. Each axis is padded at its upper end to a multiple of 4: replicate padding for the image,
  zero padding for the region masks
- the region masks (KiTS23: kidney = {1, 2, 3}, masses = {2, 3}, tumor = {2}; -1 counts as background) are pooled the
  same way and stored as uint8 fractions round(255 * frac)
- stored per case as <key>_ctx.npy (float16, (c, z, y, x)) and <key>_ctxseg.npy (uint8, (n_regions, z, y, x)) in
  <preprocessed dataset folder>/context_F4 (or $ASC_CONTEXT_DIR), read with np.load(..., mmap_mode='r')

Context crop (training, validation and inference):
- patch center c (fullres voxel coordinates, per axis) = patch start + patch_size // 2
- context index of the center: kc = floor((c - 1.5) / 4 + 0.5), crop [kc - 48, kc + 48) -> 96^3
- with this convention the patch covers (up to < 1 context voxel) the crop indices [32, 64)
- out-of-volume voxels: image 0, valid 0. Network input [context image, valid mask] (2, 96, 96, 96) float32, auxiliary
  target ctx_seg / 255. (3, 96, 96, 96) float32
"""
import math
import os
import warnings
from typing import List, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from batchgenerators.utilities.file_and_folder_operations import join, isdir, isfile, load_json

CONTEXT_FACTOR = 4
CONTEXT_CROP_SIZE = 96
CONTEXT_FOLDER_NAME = f'context_F{CONTEXT_FACTOR}'
CONTEXT_INFO_FILE = 'context_info.json'
CONTEXT_DIR_ENV = 'ASC_CONTEXT_DIR'
# make_context works on slabs of this many fullres slices (first spatial axis) so that its memory stays bounded
# (largest KiTS23 case: 1437 x 622 x 622). Must be a multiple of the context factor
SLAB_SIZE = 160


def get_context_folder(preprocessed_dataset_folder_base: str) -> str:
    """
    preprocessed_dataset_folder_base is the dataset folder in nnUNet_preprocessed (e.g. .../Dataset1021_KiTS2023), not
    the configuration subfolder. $ASC_CONTEXT_DIR overrides the default location.
    """
    return os.environ.get(CONTEXT_DIR_ENV, join(preprocessed_dataset_folder_base, CONTEXT_FOLDER_NAME))


def get_context_files(context_folder: str, identifier: str) -> Tuple[str, str]:
    return join(context_folder, identifier + '_ctx.npy'), join(context_folder, identifier + '_ctxseg.npy')


def get_context_regions(label_manager) -> List[List[int]]:
    """
    labels of every channel of the auxiliary context target, in the order of the network's segmentation heads: the
    regions of region-based training (KiTS23: [[1, 2, 3], [2, 3], [2]]), the foreground labels otherwise
    """
    if label_manager.has_regions:
        regions = [list(r) if isinstance(r, (tuple, list)) else [r] for r in label_manager.foreground_regions]
    else:
        regions = [[i] for i in label_manager.foreground_labels]
    return [[int(i) for i in r] for r in regions]


def verify_context_folder(context_folder: str, identifiers: Sequence[str], source_folder: str = None,
                          regions: Sequence[Sequence[int]] = None):
    """
    Raises a FileNotFoundError that says how to fix things if the context folder or the context of any of the
    identifiers is missing. If source_folder (the preprocessed folder the cases are loaded from) and / or regions (see
    get_context_regions) are given, they are checked against the context_info.json written by the precompute script.
    """
    how_to = (f"Compute the context with\n"
              f"    nnUNetv2_precompute_context -d DATASET_ID -c CONFIGURATION\n"
              f"(existing files are skipped), or point ${CONTEXT_DIR_ENV} to a folder that holds it.")
    if not isdir(context_folder):
        raise FileNotFoundError(f"Context folder {context_folder} does not exist. {how_to}")
    missing = [i for i in identifiers if not all([isfile(f) for f in get_context_files(context_folder, i)])]
    if len(missing) > 0:
        raise FileNotFoundError(f"{len(missing)} of {len(identifiers)} cases have no context in {context_folder} "
                                f"(e.g. {missing[:5]}). {how_to}")
    info_file = join(context_folder, CONTEXT_INFO_FILE)
    if not isfile(info_file):
        warnings.warn(f'{info_file} is missing, cannot verify that the context matches the training data')
        return
    info = load_json(info_file)
    if info['factor'] != CONTEXT_FACTOR:
        raise RuntimeError(f"Context in {context_folder} was computed with factor {info['factor']}, expected "
                           f"{CONTEXT_FACTOR}")
    if source_folder is not None and info['data_identifier'] != os.path.basename(os.path.normpath(source_folder)):
        raise RuntimeError(f"Context in {context_folder} was computed from {info['data_identifier']}, but the data is "
                           f"loaded from {source_folder}")
    # the same number of channels is not enough: another region order would silently permute the auxiliary targets
    if regions is not None and info['regions'] != [[int(i) for i in r] for r in regions]:
        raise RuntimeError(f"Context target in {context_folder} has the regions {info['regions']}, but the network is "
                           f"trained with {[list(r) for r in regions]}. Recompute it with --overwrite")


def _as_tensor(x) -> torch.Tensor:
    # x can be a torch.Tensor, a np.ndarray / np.memmap or what slicing a blosc2 NDArray returns (np.ndarray)
    if isinstance(x, torch.Tensor):
        return x
    return torch.from_numpy(np.array(x))


def _pool(x: torch.Tensor, factor: int, pad_mode: str) -> torch.Tensor:
    """
    x: (c, z, y, x) float32 -> (c, ceil(z / f), ceil(y / f), ceil(x / f)). Padding is added at the upper end of every
    axis only, so that context voxel k always covers [f * k, f * k + f)
    """
    pad = [(-s) % factor for s in x.shape[1:]]
    if any(pad):
        # F.pad lists the last axis first. replicate padding of 3 axes needs a 5D input
        x = F.pad(x[None], (0, pad[2], 0, pad[1], 0, pad[0]), mode=pad_mode)[0]
    return F.avg_pool3d(x[None], factor)[0]


def make_context(image: Union[np.ndarray, torch.Tensor], factor: int = CONTEXT_FACTOR,
                 slab_size: int = SLAB_SIZE) -> torch.Tensor:
    """
    image: preprocessed (normalised) fullres image (c, z, y, x). np.ndarray, blosc2 NDArray (only the slab being
    processed is decompressed) or torch.Tensor.
    Returns the context (c, ceil(z / f), ceil(y / f), ceil(x / f)) as float16 torch.Tensor (same device as image if
    image is a tensor). float16 is the storage format; inference uses the same rounding as training this way.
    """
    assert slab_size % factor == 0, 'slab_size must be a multiple of factor'
    slabs = []
    # slab borders are multiples of factor, so only the last slab ever gets padded along the first axis
    for z0 in range(0, image.shape[1], slab_size):
        x = _as_tensor(image[:, z0:z0 + slab_size]).float()
        slabs.append(_pool(x, factor, 'replicate').half())
    return torch.cat(slabs, 1)


def make_context_target(seg: Union[np.ndarray, torch.Tensor], regions: Sequence[Sequence[int]],
                        factor: int = CONTEXT_FACTOR, slab_size: int = SLAB_SIZE) -> torch.Tensor:
    """
    seg: fullres segmentation (1, z, y, x) with labels (-1 = outside of the nonzero mask, counts as background).
    regions: labels of each region, e.g. [[1, 2, 3], [2, 3], [2]].
    Returns (len(regions), ceil(z / f), ceil(y / f), ceil(x / f)) uint8 = round(255 * fraction of the f^3 block that
    lies inside the region). Blocks reaching beyond the volume are zero padded (the outside counts as background).
    """
    assert slab_size % factor == 0, 'slab_size must be a multiple of factor'
    slabs = []
    for z0 in range(0, seg.shape[1], slab_size):
        s = _as_tensor(seg[0, z0:z0 + slab_size])
        channels = []
        for r in regions:
            mask = torch.isin(s, torch.tensor(list(r), dtype=s.dtype, device=s.device)).float()[None]
            # fractions are multiples of 1 / f^3, exact in float32
            channels.append(torch.round(_pool(mask, factor, 'constant') * 255).to(torch.uint8))
        slabs.append(torch.cat(channels, 0))
    return torch.cat(slabs, 1)


def get_context_bbox(center: Sequence[int], crop_size: int = CONTEXT_CROP_SIZE,
                     factor: int = CONTEXT_FACTOR) -> List[List[int]]:
    """
    center: patch center c in fullres voxel coordinates (patch start + patch_size // 2), may lie outside the image.
    Returns the context crop [[kc - crop_size // 2, kc + crop_size // 2], ...] (half open), with
    kc = floor((c - (f - 1) / 2) / f + 0.5), i.e. floor((c - 1.5) / 4 + 0.5) for f = 4
    """
    bbox = []
    for c in center:
        kc = math.floor((float(c) - (factor - 1) / 2) / factor + 0.5)
        bbox.append([kc - crop_size // 2, kc - crop_size // 2 + crop_size])
    return bbox


def _crop_slicers(bbox: List[List[int]], shape: Sequence[int]):
    """slicers for the part of bbox inside an array of the given spatial shape, None if there is no overlap"""
    src, dst = [], []
    for (lo, hi), n in zip(bbox, shape):
        a, b = max(lo, 0), min(hi, n)
        if b <= a:
            return None, None
        src.append(slice(a, b))
        dst.append(slice(a - lo, b - lo))
    return tuple(src), tuple(dst)


def _empty_like_source(src, shape) -> Union[np.ndarray, torch.Tensor]:
    if isinstance(src, torch.Tensor):
        return torch.zeros(shape, dtype=torch.float32, device=src.device)
    return np.zeros(shape, dtype=np.float32)


def crop_context(ctx: Union[np.ndarray, torch.Tensor], center: Sequence[int], crop_size: int = CONTEXT_CROP_SIZE,
                 factor: int = CONTEXT_FACTOR, out: Union[np.ndarray, torch.Tensor] = None):
    """
    ctx: context volume (c, z, y, x) (np.memmap from the context folder or the torch.Tensor of make_context).
    Returns the network input (c + 1, s, s, s) float32 = [context image channels, valid mask], with image 0 and valid 0
    outside of the volume. Same array type as ctx, or written into out (np.ndarray / torch.Tensor of that shape)
    """
    bbox = get_context_bbox(center, crop_size, factor)
    if out is None:
        out = _empty_like_source(ctx, (ctx.shape[0] + 1, *[crop_size] * len(bbox)))
    out[...] = 0
    src, dst = _crop_slicers(bbox, ctx.shape[1:])
    if src is not None:
        # this reads only the needed part of a memmap. float16 -> float32 happens during the assignment
        out[(slice(0, ctx.shape[0]), *dst)] = ctx[(slice(None), *src)]
        out[(ctx.shape[0], *dst)] = 1
    return out


def crop_context_target(ctx_seg: Union[np.ndarray, torch.Tensor], center: Sequence[int],
                        crop_size: int = CONTEXT_CROP_SIZE, factor: int = CONTEXT_FACTOR,
                        out: Union[np.ndarray, torch.Tensor] = None):
    """
    ctx_seg: uint8 region fractions (n_regions, z, y, x). Returns ctx_seg / 255. cropped like crop_context,
    (n_regions, s, s, s) float32, 0 outside of the volume
    """
    bbox = get_context_bbox(center, crop_size, factor)
    if out is None:
        out = _empty_like_source(ctx_seg, (ctx_seg.shape[0], *[crop_size] * len(bbox)))
    out[...] = 0
    src, dst = _crop_slicers(bbox, ctx_seg.shape[1:])
    if src is not None:
        out[(slice(None), *dst)] = ctx_seg[(slice(None), *src)]
        out /= 255.
    return out
