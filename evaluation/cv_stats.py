"""
5-fold cross-validation statistics of all models: the compared models and the ASC-UNet ablations (raw predictions of
checkpoint_final, no TTA, no postprocessing).

Input: for every model and fold the validation predictions written by nnUNetv2_train and the official KiTS23 metrics
of these predictions (validation/evaluation.csv, written by kits23_compute_metrics, see README).

Output (in --out): cv_stats.json and cv_stats.md with
- per fold: mean Dice / mean SD (mean over the 3 HECs) of every model
- pooled over all cases: per-HEC Dice and SD
- paired per-case comparison of ASC-UNet with every other model: mean and median difference, percentile bootstrap
  95% CI of the mean difference (10,000 resamples), two-sided Wilcoxon signed-rank p, cases better / worse by > 0.01;
  Holm correction over the tests against the compared models
- extra-renal false positives: cases with a predicted kidney-region component (labels 1-3, 26-connectivity) of at least
  1 mL without any overlap with the GT kidney region; exact McNemar test against ASC-UNet; mean Dice difference on the
  cases in which the other model has such a component
- parameter count (unique tensors of checkpoint_final) and the median epoch time of one fold

    python evaluation/cv_stats.py --results $nnUNet_results/Dataset220_KiTS2023 --gt /path/to/kits23/dataset \
        --out cv_stats -np 6
"""
import argparse
import csv
import glob
import json
import os
import re
from datetime import datetime
from functools import partial
from multiprocessing import Pool

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.stats import binomtest, wilcoxon

MODELS = [  # key, trainer, display name, group
    ('nnunet', 'nnUNetTrainerBench', 'nnU-Net', 'main'),
    ('umamba', 'nnUNetTrainerBench_UMambaBot', 'U-Mamba Bot', 'main'),
    ('segmamba', 'nnUNetTrainerBench_SegMamba', 'SegMamba', 'main'),
    ('swinunetr', 'nnUNetTrainerBench_SwinUNETR', 'SwinUNETR', 'main'),
    ('ascunet', 'nnUNetTrainerASCUNet', 'ASC-UNet', 'main'),
    ('nohsla', 'nnUNetTrainerASCUNet_noHSLA', 'w/o HSLA', 'abl'),
    ('noctx', 'nnUNetTrainerASCUNet_noCtx', 'w/o context branch', 'abl'),
    ('ctxconv', 'nnUNetTrainerASCUNet_CtxConv', 'context Mamba -> conv pyramid', 'abl'),
    ('hslamamba', 'nnUNetTrainerASCUNet_HSLAMamba', 'HSLA attention -> Mamba', 'abl'),
    ('noaux', 'nnUNetTrainerASCUNet_noAux', 'w/o auxiliary context loss', 'abl'),
    ('nozi', 'nnUNetTrainerASCUNet_noZeroInit', 'w/o zero init', 'abl'),
    ('nomirror', 'nnUNetTrainerASCUNet_noMirrorSync', 'w/o synchronized mirroring', 'abl'),
    ('dualcnn', 'nnUNetTrainerASCUNet_CtxConv_noHSLA', 'CNN only (conv pyramid context, w/o HSLA)', 'abl'),
]
TR = {k: tr for k, tr, _, _ in MODELS}
NAMES = {k: n for k, _, n, _ in MODELS}
DICE = ('Dice_kidney', 'Dice_masses', 'Dice_tumor')
SD = ('SD_kidney', 'SD_masses', 'SD_tumor')
REF = 'ascunet'
FP_ML = 1.0  # minimum volume of an extra-renal false positive component
S26 = np.ones((3, 3, 3), bool)
TS_RE = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+): (.*)$')


def fold_dir(results, tr, fold, plans='nnUNetPlans', configuration='3d_fullres'):
    return os.path.join(results, f'{tr}__{plans}__{configuration}', f'fold_{fold}')


def load_eval(path):
    return {r['caseID']: {k: float(v) for k, v in r.items() if k != 'caseID'}
            for r in csv.DictReader(open(path)) if r['caseID'] != 'average'}


def bbox(mask):
    sl = []
    for ax in range(mask.ndim):
        nz = np.flatnonzero(mask.any(axis=tuple(a for a in range(mask.ndim) if a != ax)))
        if len(nz) == 0:
            return None
        sl.append(slice(int(nz[0]), int(nz[-1]) + 1))
    return tuple(sl)


def extra_renal_fp(case, pred_dir, gt_dir):
    """volumes (mL) of the predicted foreground components that do not overlap the GT kidney region"""
    gt_img = nib.load(os.path.join(gt_dir, case, 'segmentation.nii.gz'))
    gt = np.asarray(gt_img.dataobj) > 0
    pred_img = nib.load(os.path.join(pred_dir, case + '.nii.gz'))
    pred = np.asarray(pred_img.dataobj) > 0
    zooms = np.array(gt_img.header.get_zooms()[:3], float)
    assert pred.shape == gt.shape and np.allclose(pred_img.header.get_zooms()[:3], zooms, atol=1e-3), case
    sl = bbox(pred)
    if sl is None:
        return case, []
    lab, n = ndimage.label(pred[sl], S26)
    ml = np.bincount(lab.ravel(), minlength=n + 1) * float(np.prod(zooms)) / 1000
    overlap = np.bincount(lab[gt[sl]], minlength=n + 1)
    return case, [float(ml[i]) for i in range(1, n + 1) if overlap[i] == 0]


def fp_cases(results, gt_dir, cache_dir, key, fold, n_proc):
    """{case: [volume mL, ...]} of the extra-renal components of one model and fold (cached)"""
    cache = os.path.join(cache_dir, f'fp_{key}_fold{fold}.json')
    if not os.path.isfile(cache):
        vdir = os.path.join(fold_dir(results, TR[key], fold), 'validation')
        cases = sorted(c[:-7] for c in os.listdir(vdir) if c.endswith('.nii.gz'))
        with Pool(n_proc, maxtasksperchild=4) as p:
            res = dict(p.imap_unordered(partial(extra_renal_fp, pred_dir=vdir, gt_dir=gt_dir), cases))
        os.makedirs(cache_dir, exist_ok=True)
        json.dump(res, open(cache, 'w'))
    return json.load(open(cache))


def paired(a, b, rng, n_boot=10000):
    d = a - b
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return dict(diff=float(d.mean()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                median=float(np.median(d)), p=float(wilcoxon(a, b).pvalue) if np.any(d) else 1.0,
                better=int((d > 0.01).sum()), worse=int((d < -0.01).sum()))


def holm(pvalues):
    order = np.argsort(pvalues)
    adj, run = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adj[i] = run
    return adj


def epoch_times(folder):
    """epoch time of every epoch (last occurrence over all training logs of the run)"""
    epoch_t = {}
    for f in sorted(glob.glob(os.path.join(folder, 'training_log_*.txt'))):
        ep = None
        for line in open(f, errors='replace'):
            m = TS_RE.match(line.rstrip('\n'))
            if not m:
                continue
            msg = m.group(2).strip()
            if re.fullmatch(r'Epoch \d+', msg):
                ep = int(msg.split()[1])
            elif msg.startswith('Epoch time:') and ep is not None:
                epoch_t[ep] = float(msg.split()[2])
    return epoch_t


def n_params(checkpoint):
    """unique tensors only: dynamic_network_architectures registers every conv twice (conv / all_modules.i) and the
    UNetDecoder keeps a reference to the encoder, so the state_dict repeats shared tensors"""
    import torch
    sd = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)['network_weights']
    uniq = {(v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape)): v.numel() for k, v in sd.items()
            if v.is_floating_point() and 'running_' not in k}
    return sum(uniq.values())


def main():
    ap = argparse.ArgumentParser(description='5-fold CV statistics of all models')
    ap.add_argument('--results', required=True, help='nnUNet_results/<dataset> folder with the trained models')
    ap.add_argument('--gt', required=True, help='KiTS23 dataset folder (case_XXXXX/segmentation.nii.gz)')
    ap.add_argument('--out', default='cv_stats', help='output folder. Default: cv_stats')
    ap.add_argument('--cost_fold', type=int, default=1, help='fold used for parameters / epoch time. Default: 1')
    ap.add_argument('-np', type=int, default=6, help='processes for the false positive analysis. Default: 6')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cache_dir = os.path.join(args.out, 'cache')

    def eval_file(k, f):
        return os.path.join(fold_dir(args.results, TR[k], f), 'validation', 'evaluation.csv')

    folds_of = {k: [f for f in range(5) if os.path.isfile(eval_file(k, f))] for k in TR}
    ref_folds = folds_of[REF]
    ev = {k: {f: load_eval(eval_file(k, f)) for f in folds_of[k]} for k in TR}
    out = dict(folds=folds_of, models={k: dict(name=NAMES[k], group=g) for k, _, _, g in MODELS})
    lines = ['# 5-fold CV of all models (raw predictions, checkpoint_final, no TTA, no postprocessing)', '',
             '## Folds available', ''] + [f'- {NAMES[k]}: {folds_of[k]}' for k in TR]

    # per fold mean Dice
    lines += ['', '## Per fold: mean Dice (mean over the 3 HECs)', '',
              '| model | ' + ' | '.join(f'fold {f}' for f in range(5)) + ' | mean +- std | ASC-UNet better in |',
              '|' + '---|' * 8]
    per_fold = {k: {f: float(np.mean([[ev[k][f][c][h] for h in DICE] for c in ev[k][f]])) for f in folds_of[k]}
                for k in TR}
    for k in TR:
        if not per_fold[k]:
            continue
        v = np.array(list(per_fold[k].values()))
        common = [f for f in folds_of[k] if f in ref_folds]
        wins = sum(per_fold[REF][f] > per_fold[k][f] for f in common) if k != REF else None
        if wins is not None:
            out.setdefault('wins', {})[k] = [int(wins), len(common)]
        lines.append(f'| {NAMES[k]} | ' + ' | '.join(f'{per_fold[k][f]:.4f}' if f in per_fold[k] else '-'
                                                     for f in range(5)) +
                     f' | {v.mean():.4f} +- {v.std(ddof=1) if len(v) > 1 else 0:.4f} | ' +
                     ('' if wins is None else f'{wins}/{len(common)}') + ' |')
    out['per_fold'] = per_fold
    out['n_per_fold'] = {k: {f: len(ev[k][f]) for f in folds_of[k]} for k in TR}
    out['per_fold_sd'] = {k: {f: float(np.mean([[ev[k][f][c][h] for h in SD] for c in ev[k][f]]))
                              for f in folds_of[k]} for k in TR}

    # pooled over each model's folds
    rng = np.random.default_rng(0)
    rng_fp = np.random.default_rng(1)  # separate stream for the FP-subset CIs
    lines += ['', '## Pooled over the available folds', '',
              '| model | n | Dice K | Dice M | Dice T | mean Dice | SD K | SD M | SD T | mean SD |', '|' + '---|' * 10]
    x = {}
    for k in TR:
        cases = [(c, f) for f in folds_of[k] for c in sorted(ev[k][f])]
        x[k] = {cf: np.array([ev[k][cf[1]][cf[0]][h] for h in DICE + SD]) for cf in cases}
        if not cases:
            continue
        a = np.mean(list(x[k].values()), 0)
        out.setdefault('pooled', {})[k] = dict(n=len(cases), **dict(zip(DICE + SD, a.tolist())),
                                               mean_dice=float(a[:3].mean()), mean_sd=float(a[3:].mean()))
        lines.append(f'| {NAMES[k]} | {len(cases)} | ' + ' | '.join(f'{v:.4f}' for v in a[:3]) +
                     f' | **{a[:3].mean():.4f}** | ' + ' | '.join(f'{v:.4f}' for v in a[3:]) +
                     f' | **{a[3:].mean():.4f}** |')

    # extra-renal false positives
    fp = {k: {} for k in TR}
    for k in TR:
        for f in folds_of[k]:
            for c, comps in fp_cases(args.results, args.gt, cache_dir, k, f, args.np).items():
                fp[k][(c, f)] = any(v >= FP_ML for v in comps)

    lines += ['', '## Paired comparison: ASC-UNet - model (cases of the shared folds)', '',
              '| model | n | dmean Dice [95% CI] | median | p | better/worse | dmean SD [95% CI] | p | dDice tumor '
              '[95% CI] | p | FP cases model / ASC-UNet | McNemar only-ASC : only-model, p |', '|' + '---|' * 12]
    for k in TR:
        if k == REF:
            continue
        cases = [cf for cf in x[k] if cf in x[REF]]
        if len(cases) < 2:
            continue
        A = np.array([x[REF][cf] for cf in cases])
        B = np.array([x[k][cf] for cf in cases])
        d = paired(A[:, :3].mean(1), B[:, :3].mean(1), rng)
        s = paired(A[:, 3:].mean(1), B[:, 3:].mean(1), rng)
        t = paired(A[:, 2], B[:, 2], rng)
        fa = np.array([fp[REF][cf] for cf in cases])
        fb = np.array([fp[k][cf] for cf in cases])
        a_only, b_only = int((fa & ~fb).sum()), int((~fa & fb).sum())
        pm = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
        # mean Dice difference on the cases in which the other model has an extra-renal FP (describes where the
        # difference is; selecting on one model's errors is not a causal decomposition)
        fp_sub = (dict(n=int(fb.sum()), **paired(A[fb, :3].mean(1), B[fb, :3].mean(1), rng_fp))
                  if fb.sum() > 1 else None)
        out.setdefault('paired', {})[k] = dict(n=len(cases), folds=sorted({f for _, f in cases}), dice=d, sd=s,
                                               dice_tumor=t, fp_model=int(fb.sum()), fp_ascunet=int(fa.sum()),
                                               fp_only_ascunet=a_only, fp_only_model=b_only, fp_mcnemar_p=pm,
                                               fp_subset=fp_sub)
        lines.append(f"| {NAMES[k]} | {len(cases)} | {d['diff']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | "
                     f"{d['median']:+.4f} | {d['p']:.3g} | {d['better']}/{d['worse']} | {s['diff']:+.4f} "
                     f"[{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] | {s['p']:.3g} | {t['diff']:+.4f} "
                     f"[{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] | {t['p']:.3g} | {int(fb.sum())} / {int(fa.sum())} | "
                     f"{a_only} : {b_only}, {pm:.3g} |")

    main_keys = [k for k, _, _, g in MODELS if g == 'main' and k != REF and k in out.get('paired', {})]
    tests = [(k, m, out['paired'][k][m]['p']) for k in main_keys for m in ('dice', 'sd', 'dice_tumor')]
    if tests:
        adj = holm([t[2] for t in tests])
        out['holm_main'] = dict(n_tests=len(tests), max_adjusted_p=float(max(adj)),
                                adjusted={f'{k}/{m}': float(a) for (k, m, _), a in zip(tests, adj)})
        lines += ['', f'Holm over the {len(tests)} tests against the compared models (Wilcoxon p of mean Dice / mean SD '
                  f'/ tumor Dice): max adjusted p = {max(adj):.3g}']
    lines += ['', '## Cases where the other model has an extra-renal FP: ASC-UNet - model', '',
              '| model | n | dmean Dice [95% CI] | median | p |', '|---|---|---|---|---|']
    for k, r in out.get('paired', {}).items():
        q = r.get('fp_subset')
        if q:
            lines.append(f"| {NAMES[k]} | {q['n']} | {q['diff']:+.4f} [{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}] | "
                         f"{q['median']:+.4f} | {q['p']:.3g} |")

    lines += ['', '## Extra-renal FP cases per fold', '', '| model | ' + ' | '.join(f'fold {f}' for f in range(5)) +
              ' | total | share |', '|' + '---|' * 8]
    for k in TR:
        cnt = {f: sum(v for (c, ff), v in fp[k].items() if ff == f) for f in folds_of[k]}
        n = len(fp[k])
        if n:
            tot = sum(cnt.values())
            lines.append(f'| {NAMES[k]} | ' + ' | '.join(str(cnt[f]) if f in cnt else '-' for f in range(5)) +
                         f' | {tot} | {tot / n:.1%} |')
            out.setdefault('fp_per_fold', {})[k] = dict(per_fold=cnt, total=tot, n=n)

    # cost: parameters and median epoch time of one fold
    lines += ['', f'## Cost (fold {args.cost_fold})', '', '| model | params (M) | median epoch time (s) |',
              '|---|---|---|']
    for k in TR:
        folder = fold_dir(args.results, TR[k], args.cost_fold)
        if not os.path.isfile(os.path.join(folder, 'checkpoint_final.pth')):
            continue
        ep = epoch_times(folder)
        med = float(np.median(list(ep.values()))) if ep else float('nan')
        npar = n_params(os.path.join(folder, 'checkpoint_final.pth')) / 1e6
        out.setdefault('cost', {})[k] = dict(params_m=npar, epoch_s=med)
        lines.append(f'| {NAMES[k]} | {npar:.2f} | {med:.1f} |')

    json.dump(out, open(os.path.join(args.out, 'cv_stats.json'), 'w'), indent=1, default=str)
    open(os.path.join(args.out, 'cv_stats.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
