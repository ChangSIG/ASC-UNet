import os

import numpy as np
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainerBench(nnUNetTrainer):
    """
    Shared training protocol of all models in the comparison. Used as is, this is the nnU-Net baseline (PlainConvUNet
    from the plans); every other model derives from it and differs only in the network (and, for SwinUNETR, the
    optimizer).

    - 500 epochs (poly LR schedule over 500 epochs), evaluated with checkpoint_final
    - checkpoint_latest.pth every 10 epochs, so that an interrupted run can be resumed with --c
    - the fold's validation cases are only used for the final evaluation: the training-time pseudo Dice (logging and
      checkpoint_best) is computed on an internal validation set, a fixed (seeded, identical for every model)
      internal_val_fraction of the fold's training cases, which are then not trained on
    - final validation without mirroring TTA
    - ASC_SKIP_FINAL_VAL=1 skips the validation that runs right after training, so that it can be run as a separate
      step (nnUNetv2_train ... --val)
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 500
        self.save_every = 10
        self.internal_val_fraction = 0.1
        # fp32 parts (e.g. Mamba blocks run outside autocast) profit from TF32 tensor cores
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def get_tr_and_val_datasets(self):
        # used for training-time validation only; perform_actual_validation still evaluates do_split()'s val keys
        tr_keys, _ = self.do_split()
        n_val = int(round(len(tr_keys) * self.internal_val_fraction)) if self.fold != 'all' else 0
        if 0 < n_val < len(tr_keys):
            keys = list(np.sort(tr_keys))
            np.random.RandomState(12345 + self.fold).shuffle(keys)
            val_keys, tr_keys = keys[:n_val], keys[n_val:]
            self.print_to_log_file(f"Internal validation (checkpoint_best): {len(tr_keys)} training and {n_val} "
                                   f"internal validation cases taken from the fold's training cases")
        else:
            _, val_keys = self.do_split()
        dataset_tr = self.dataset_class(self.preprocessed_dataset_folder, tr_keys,
                                        folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage)
        dataset_val = self.dataset_class(self.preprocessed_dataset_folder, val_keys,
                                         folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage)
        return dataset_tr, dataset_val

    def perform_actual_validation(self, save_probabilities: bool = False):
        if os.environ.get('ASC_SKIP_FINAL_VAL', '0') == '1':
            self.print_to_log_file("ASC_SKIP_FINAL_VAL=1: skipping validation, run it with --val")
            return
        # no mirroring TTA for any model
        axes = self.inference_allowed_mirroring_axes
        self.inference_allowed_mirroring_axes = None
        try:
            super().perform_actual_validation(save_probabilities)
        finally:
            self.inference_allowed_mirroring_axes = axes
