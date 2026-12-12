#!/usr/bin/env bash
# Complete KiTS23 pipeline: data conversion, planning / preprocessing, context precomputation, 5-fold training of all
# models, official KiTS23 metrics and the cross-validation statistics.
#
#   bash scripts/run_kits23.sh /path/to/kits23/dataset
#
# nnUNet_raw, nnUNet_preprocessed and nnUNet_results must be set (see documentation/setting_up_paths.md).
# Every training job runs on one GPU; set CUDA_VISIBLE_DEVICES to choose it. The jobs are independent and can be
# distributed over several GPUs by hand.
set -euo pipefail

KITS_DIR="${1:?usage: $0 /path/to/kits23/dataset}"
DATASET_ID=220
DATASET=Dataset220_KiTS2023
CONFIG=3d_fullres

: "${nnUNet_raw:?set nnUNet_raw}" "${nnUNet_preprocessed:?set nnUNet_preprocessed}" "${nnUNet_results:?set nnUNet_results}"

# 1. conversion to the nnU-Net format, planning and preprocessing
python -m nnunetv2.dataset_conversion.Dataset220_KiTS2023 "$KITS_DIR" -d "$DATASET_ID"
nnUNetv2_plan_and_preprocess -d "$DATASET_ID" -c "$CONFIG" --verify_dataset_integrity

# 2. low-resolution context of every case (needed by all ASC-UNet trainers except _noCtx)
nnUNetv2_precompute_context -d "$DATASET_ID" -c "$CONFIG" -np 4

# 3. training; the validation predictions of checkpoint_final are written to fold_X/validation
TRAINERS=(
    nnUNetTrainerBench                    # nnU-Net
    nnUNetTrainerBench_UMambaBot          # U-Mamba Bot
    nnUNetTrainerBench_SegMamba           # SegMamba
    nnUNetTrainerBench_SwinUNETR          # SwinUNETR (needs monai)
    nnUNetTrainerASCUNet                  # ASC-UNet
    nnUNetTrainerASCUNet_noCtx            # ablations
    nnUNetTrainerASCUNet_noHSLA
    nnUNetTrainerASCUNet_CtxConv_noHSLA
    nnUNetTrainerASCUNet_CtxConv
    nnUNetTrainerASCUNet_HSLAMamba
    nnUNetTrainerASCUNet_noAux
    nnUNetTrainerASCUNet_noZeroInit
    nnUNetTrainerASCUNet_noMirrorSync
)
for tr in "${TRAINERS[@]}"; do
    for fold in 0 1 2 3 4; do
        nnUNetv2_train "$DATASET_ID" "$CONFIG" "$fold" -tr "$tr"
        # official KiTS23 metrics -> fold_X/validation/evaluation.csv
        kits23_compute_metrics "$nnUNet_results/$DATASET/${tr}__nnUNetPlans__${CONFIG}/fold_${fold}/validation" \
            -num_processes 6
    done
done

# 4. cross-validation statistics -> cv_stats/cv_stats.md, cv_stats/cv_stats.json
python evaluation/cv_stats.py --results "$nnUNet_results/$DATASET" --gt "$KITS_DIR" --out cv_stats -np 6
