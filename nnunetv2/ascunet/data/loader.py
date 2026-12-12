"""
Data loading for ASC-UNet.

ASCDataLoader is nnU-Net's nnUNetDataLoader (same case / patch sampling, same transforms) that additionally
returns, for every patch, the context crop centred on that patch:
    'context':    (b, c + 1, 96, 96, 96) float32, [context image, valid mask]
    'ctx_target': (b, n_regions, 96, 96, 96) float32, region fractions in [0, 1]
Alignment is center only. SyncedMirrorTransform replaces nnU-Net's MirrorTransform and flips the context together with
the patch; all other transforms ignore the extra keys (they only touch 'image' / 'segmentation'), i.e. rotation,
scaling and intensity augmentation are not replayed on the context.
"""
from typing import Union, Tuple, List

import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from threadpoolctl import threadpool_limits

from nnunetv2.ascunet.data.context import CONTEXT_CROP_SIZE, CONTEXT_FACTOR, crop_context, crop_context_target, \
    get_context_files, get_context_regions, verify_context_folder
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetBaseDataset
from nnunetv2.utilities.label_handling.label_handling import LabelManager

CONTEXT_KEYS = ('context', 'ctx_target')


class SyncedMirrorTransform(MirrorTransform):
    """
    MirrorTransform that also flips 'context' and 'ctx_target' along the axes sampled for image and segmentation.
    The context crop is centred on the patch, so flipping both about their own centers keeps them aligned.
    """
    def apply(self, data_dict, **params):
        data_dict = super().apply(data_dict, **params)
        if len(params['axes']) > 0:
            axes = [i + 1 for i in params['axes']]
            for k in CONTEXT_KEYS:
                if data_dict.get(k) is not None:
                    data_dict[k] = torch.flip(data_dict[k], axes)
        return data_dict


def _all_transforms(t: BasicTransform):
    """t and every transform nested in it (ComposeTransforms, RandomTransform, OneOfTransform)"""
    yield t
    children = getattr(t, 'transforms', None) or getattr(t, 'list_of_transforms', None) or []
    if isinstance(getattr(t, 'transform', None), BasicTransform):
        children = [t.transform]
    for c in children:
        yield from _all_transforms(c)


def replace_mirror_transform(transforms: ComposeTransforms, mirror_axes: Union[Tuple[int, ...], None]) \
        -> ComposeTransforms:
    """
    swaps nnU-Net's MirrorTransform for SyncedMirrorTransform (same allowed axes), leaves everything else as is.
    Raises if the pipeline would flip the patch without the context (MirrorTransform not found at the top level although
    mirror_axes is not empty, or nested inside another transform)
    """
    n_replaced = 0
    for i, t in enumerate(transforms.transforms):
        if type(t) is MirrorTransform:
            transforms.transforms[i] = SyncedMirrorTransform(allowed_axes=t.allowed_axes)
            n_replaced += 1
    n_expected = 1 if mirror_axes is not None and len(mirror_axes) > 0 else 0
    n_unsynced = sum([type(t) is MirrorTransform for t in _all_transforms(transforms)])
    if n_replaced != n_expected or n_unsynced > 0:
        raise RuntimeError(f'Expected {n_expected} MirrorTransform at the top level of the training transforms '
                           f'(mirror_axes {mirror_axes}), replaced {n_replaced}, {n_unsynced} left that would not flip '
                           f'the context')
    return transforms


class ASCDataLoader(nnUNetDataLoader):
    def __init__(self,
                 data: nnUNetBaseDataset,
                 batch_size: int,
                 patch_size: Union[List[int], Tuple[int, ...], np.ndarray],
                 final_patch_size: Union[List[int], Tuple[int, ...], np.ndarray],
                 label_manager: LabelManager,
                 oversample_foreground_percent: float = 0.0,
                 sampling_probabilities: Union[List[int], Tuple[int, ...], np.ndarray] = None,
                 pad_sides: Union[List[int], Tuple[int, ...]] = None,
                 probabilistic_oversampling: bool = False,
                 transforms=None,
                 *,
                 context_folder: str,
                 context_crop_size: int = CONTEXT_CROP_SIZE,
                 context_factor: int = CONTEXT_FACTOR):
        """
        Same arguments as nnUNetDataLoader plus the folder written by nnunetv2.ascunet.scripts.precompute_context.
        patch_size is the patch that is cropped from the case (enlarged initial patch for training, final patch for
        validation). SpatialTransform(random_crop=False) cuts the final patch out of its center, so the context is
        always centred on bbox_lbs + patch_size // 2.
        """
        super().__init__(data, batch_size, patch_size, final_patch_size, label_manager, oversample_foreground_percent,
                         sampling_probabilities, pad_sides, probabilistic_oversampling, transforms)
        assert not self.patch_size_was_2d, 'ASCDataLoader only supports 3D patches'
        verify_context_folder(context_folder, data.identifiers, data.source_folder, get_context_regions(label_manager))
        self.context_folder = context_folder
        self.context_crop_size = context_crop_size
        self.context_factor = context_factor
        # memmaps are opened per sample (header only), not cached: an open memmap holds a file descriptor, a cache would
        # hold 2 per case in every worker (~800 for a KiTS23 fold) against the usual soft limit of 1024. Pages live in the
        # (shared) OS page cache
        self.context_shape, self.ctx_target_shape = self.determine_context_shapes()

    def determine_context_shapes(self):
        # only read the headers here, do not cache memmaps in the main process
        ctx_file, ctx_seg_file = get_context_files(self.context_folder, self._data.identifiers[0])
        n_ctx = np.load(ctx_file, mmap_mode='r').shape[0]
        n_regions = np.load(ctx_seg_file, mmap_mode='r').shape[0]
        crop = [self.context_crop_size] * len(self.patch_size)
        return (self.batch_size, n_ctx + 1, *crop), (self.batch_size, n_regions, *crop)

    def get_context(self, identifier: str, image_shape: Tuple[int, ...]):
        ctx_file, ctx_seg_file = get_context_files(self.context_folder, identifier)
        ctx = np.load(ctx_file, mmap_mode='r')
        ctx_seg = np.load(ctx_seg_file, mmap_mode='r')
        expected = tuple([int(np.ceil(i / self.context_factor)) for i in image_shape])
        if ctx.shape[1:] != expected or ctx_seg.shape[1:] != expected:
            raise RuntimeError(f'Context of {identifier} has shape {ctx.shape[1:]} / {ctx_seg.shape[1:]} but the '
                               f'image has shape {tuple(image_shape)} (expected {expected}). The context folder '
                               f'{self.context_folder} is stale, recompute it with --overwrite')
        return ctx, ctx_seg

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        # preallocate memory for data and seg
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.int16)
        ctx_all = np.zeros(self.context_shape, dtype=np.float32)
        ctx_target_all = np.zeros(self.ctx_target_shape, dtype=np.float32)

        for j, i in enumerate(selected_keys):
            # oversampling foreground will improve stability of model training, especially if many patches are empty
            # (Lung for example)
            force_fg = self.get_do_oversample(j)

            data, seg, seg_prev, properties = self._data.load_case(i)

            # If we are doing the cascade then the segmentation from the previous stage will already have been loaded by
            # self._data.load_case(i) (see nnUNetDataset.load_case)
            shape = data.shape[1:]

            bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties['class_locations'])
            bbox = [[i, j] for i, j in zip(bbox_lbs, bbox_ubs)]

            # use ACVL utils for that. Cleaner.
            data_all[j] = crop_and_pad_nd(data, bbox, 0)

            seg_cropped = crop_and_pad_nd(seg, bbox, -1)
            if seg_prev is not None:
                seg_cropped = np.vstack((seg_cropped, crop_and_pad_nd(seg_prev, bbox, -1)[None]))
            seg_all[j] = seg_cropped

            # context crop centred on the patch
            center = [int(lb + p // 2) for lb, p in zip(bbox_lbs, self.patch_size)]
            ctx, ctx_seg = self.get_context(i, shape)
            crop_context(ctx, center, self.context_crop_size, self.context_factor, out=ctx_all[j])
            crop_context_target(ctx_seg, center, self.context_crop_size, self.context_factor, out=ctx_target_all[j])

        if self.transforms is not None:
            with torch.no_grad():
                with threadpool_limits(limits=1, user_api=None):
                    data_all = torch.from_numpy(data_all).float()
                    seg_all = torch.from_numpy(seg_all).to(torch.int16)
                    ctx_all = torch.from_numpy(ctx_all)
                    ctx_target_all = torch.from_numpy(ctx_target_all)
                    images = []
                    segs = []
                    contexts = []
                    ctx_targets = []
                    for b in range(self.batch_size):
                        tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b],
                                                 'context': ctx_all[b], 'ctx_target': ctx_target_all[b]})
                        images.append(tmp['image'])
                        segs.append(tmp['segmentation'])
                        contexts.append(tmp['context'])
                        ctx_targets.append(tmp['ctx_target'])
                    data_all = torch.stack(images)
                    if isinstance(segs[0], list):
                        seg_all = [torch.stack([s[i] for s in segs]) for i in range(len(segs[0]))]
                    else:
                        seg_all = torch.stack(segs)
                    ctx_all = torch.stack(contexts)
                    ctx_target_all = torch.stack(ctx_targets)
                    del segs, images, contexts, ctx_targets
            return {'data': data_all, 'target': seg_all, 'context': ctx_all, 'ctx_target': ctx_target_all,
                    'keys': selected_keys}

        return {'data': data_all, 'target': seg_all, 'context': ctx_all, 'ctx_target': ctx_target_all,
                'keys': selected_keys}
