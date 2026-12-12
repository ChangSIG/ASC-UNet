"""
Precomputes the ASC-UNet context volumes of all cases of a preprocessed configuration.

    nnUNetv2_precompute_context -d DATASET -c 3d_fullres -np 4

Output: <nnUNet_preprocessed>/<dataset>/context_F4 (or $ASC_CONTEXT_DIR, or -o) with <key>_ctx.npy (float16)
and <key>_ctxseg.npy (uint8) per case plus context_info.json. Existing files are skipped, so an interrupted run can
simply be restarted. Files are written to a temporary name first and renamed, a crash never leaves a truncated .npy.
Every worker uses one thread and processes its case in slabs of SLAB_SIZE slices: about 1 GB peak RAM per worker
for the largest KiTS23 case (1437 x 622 x 622).
"""
import argparse
import multiprocessing
import os
from time import time
from typing import List, Type

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join, isfile, load_json, save_json, maybe_mkdir_p
from tqdm import tqdm

from nnunetv2.ascunet.data.context import CONTEXT_FACTOR, CONTEXT_INFO_FILE, get_context_files, get_context_folder, \
    get_context_regions, make_context, make_context_target
from nnunetv2.paths import nnUNet_preprocessed
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class, nnUNetBaseDataset
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager


def _save_npy_atomic(filename: str, arr: np.ndarray):
    tmp = filename + '.tmp'
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    os.replace(tmp, filename)


def precompute_case(dataset_class: Type[nnUNetBaseDataset], source_folder: str, identifier: str, output_folder: str,
                    regions: List[List[int]], factor: int = CONTEXT_FACTOR, overwrite: bool = False) -> str:
    ctx_file, ctx_seg_file = get_context_files(output_folder, identifier)
    if not overwrite and isfile(ctx_file) and isfile(ctx_seg_file):
        return 'skipped'
    torch.set_num_threads(1)
    data, seg, _, _ = dataset_class(source_folder, [identifier]).load_case(identifier)
    # data / seg may be blosc2 arrays. make_context* only decompress one slab at a time
    ctx = make_context(data, factor)
    # float16 storage: intensities beyond +-65504 (not normalised data) would silently become inf
    if not torch.isfinite(ctx).all():
        raise RuntimeError(f'{identifier}: the float16 context contains inf / nan. Is the image normalised?')
    _save_npy_atomic(ctx_file, ctx.numpy())
    _save_npy_atomic(ctx_seg_file, make_context_target(seg, regions, factor).numpy())
    return 'done'


def _precompute_case_star(args):
    st = time()
    status = precompute_case(*args)
    return args[2], status, time() - st


def precompute_context(dataset_name_or_id, configuration: str = '3d_fullres', plans_identifier: str = 'nnUNetPlans',
                       output_folder: str = None, num_processes: int = 4, identifiers: List[str] = None,
                       overwrite: bool = False):
    dataset_name = maybe_convert_to_dataset_name(dataset_name_or_id)
    preprocessed_dataset_folder_base = join(nnUNet_preprocessed, dataset_name)
    plans_manager = PlansManager(join(preprocessed_dataset_folder_base, plans_identifier + '.json'))
    configuration_manager = plans_manager.get_configuration(configuration)
    dataset_json = load_json(join(preprocessed_dataset_folder_base, 'dataset.json'))
    label_manager = plans_manager.get_label_manager(dataset_json)

    source_folder = join(preprocessed_dataset_folder_base, configuration_manager.data_identifier)
    if output_folder is None:
        output_folder = get_context_folder(preprocessed_dataset_folder_base)
    maybe_mkdir_p(output_folder)

    # the auxiliary target uses the regions of region-based training (KiTS23: kidney, masses, tumor), labels otherwise
    regions = get_context_regions(label_manager)

    info = {
        'factor': CONTEXT_FACTOR,
        'data_identifier': configuration_manager.data_identifier,
        'spacing_fullres': [float(i) for i in configuration_manager.spacing],
        'spacing_context': [float(i) * CONTEXT_FACTOR for i in configuration_manager.spacing],
        'regions': regions,
        'ctx': 'float16 (c, z, y, x), avg_pool of the replicate-padded (upper end) image',
        'ctxseg': 'uint8 (n_regions, z, y, x), round(255 * fraction), zero padded (upper end)',
    }
    info_file = join(output_folder, CONTEXT_INFO_FILE)
    if isfile(info_file) and not overwrite:
        old = load_json(info_file)
        for k in ('factor', 'data_identifier', 'regions'):
            if old[k] != info[k]:
                raise RuntimeError(f'{info_file} says {k} = {old[k]}, but this run would use {info[k]}. Use another '
                                   f'output folder or --overwrite')
    save_json(info, info_file, sort_keys=False)

    dataset_class = infer_dataset_class(source_folder)
    if identifiers is None:
        identifiers = dataset_class.get_identifiers(source_folder)
    identifiers = sorted(identifiers)
    print(f'{len(identifiers)} cases from {source_folder} -> {output_folder} ({num_processes} processes)')

    jobs = [(dataset_class, source_folder, i, output_folder, regions, CONTEXT_FACTOR, overwrite) for i in identifiers]
    n_done = n_skipped = 0
    if num_processes <= 1:
        results = map(_precompute_case_star, jobs)
        for identifier, status, t in tqdm(results, total=len(jobs)):
            n_done += status == 'done'
            n_skipped += status == 'skipped'
    else:
        with multiprocessing.get_context('spawn').Pool(num_processes) as p:
            for identifier, status, t in tqdm(p.imap_unordered(_precompute_case_star, jobs), total=len(jobs)):
                n_done += status == 'done'
                n_skipped += status == 'skipped'
    print(f'computed {n_done}, skipped {n_skipped} (already present)')
    return output_folder


def precompute_context_entry():
    parser = argparse.ArgumentParser(description='Precompute the ASC-UNet context volumes (factor '
                                                 f'{CONTEXT_FACTOR} average pooling of the preprocessed images)')
    parser.add_argument('-d', type=str, required=True, help='dataset name or id')
    parser.add_argument('-c', type=str, default='3d_fullres', help='configuration. Default: 3d_fullres')
    parser.add_argument('-p', type=str, default='nnUNetPlans', help='plans identifier. Default: nnUNetPlans')
    parser.add_argument('-o', type=str, default=None,
                        help='output folder. Default: $ASC_CONTEXT_DIR or <nnUNet_preprocessed>/<dataset>/'
                             'context_F4')
    parser.add_argument('-np', type=int, default=4, help='number of processes. Default: 4')
    parser.add_argument('--cases', type=str, nargs='+', default=None, help='only these identifiers')
    parser.add_argument('--overwrite', action='store_true', help='recompute existing files')
    args = parser.parse_args()
    precompute_context(args.d, args.c, args.p, args.o, args.np, args.cases, args.overwrite)


if __name__ == '__main__':
    precompute_context_entry()
