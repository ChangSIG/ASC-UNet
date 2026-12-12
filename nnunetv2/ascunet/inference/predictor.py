"""
Sliding window inference for ASC-UNet.

ASCPredictor is nnUNetPredictor plus the context:
- the context is computed once per case with make_context from the preprocessed, unpadded image (the same function and
  float16 rounding as the offline precomputation used for training)
- every sliding window starting at s (unpadded image coordinates; pad_nd_image pads images smaller than the patch
  symmetrically) gets the context crop centred on c = s + patch_size // 2
- mirroring TTA flips the context crop together with the window
- networks without a context branch (_noCtx, other models) are run exactly like nnUNetPredictor does
Gaussian weighting, step size, result accumulation and export are those of nnUNetPredictor.

Use it exactly like nnUNetPredictor:
    predictor = ASCPredictor(tile_step_size=0.5, use_mirroring=False, device=torch.device('cuda'))
    predictor.initialize_from_trained_model_folder(model_folder, use_folds=(0,), checkpoint_name='checkpoint_final.pth')
    predictor.predict_from_files(input_folder, output_folder, ...)
or from the command line, with the arguments of nnUNetv2_predict:
    nnUNetv2_predict_asc -i IN -o OUT -d DATASET -c 3d_fullres -tr nnUNetTrainerASCUNet -f 0 \
        -chk checkpoint_final.pth --disable_tta
nnUNetv2_predict itself uses the plain nnUNetPredictor, which runs an ASC-UNet network WITHOUT context (silently wrong
predictions). Do not use it for ASC-UNet models.
"""
import itertools
from queue import Queue
from threading import Thread
from typing import Union, List, Sequence

import numpy as np
import torch
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from torch._dynamo import OptimizedModule
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from nnunetv2.ascunet.data.context import CONTEXT_CROP_SIZE, CONTEXT_FACTOR, make_context, crop_context
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from nnunetv2.utilities.helpers import empty_cache, dummy_context


def network_uses_context(network: torch.nn.Module) -> bool:
    """True for networks with an active context branch (ASCUNet with use_ctx=True), also when wrapped"""
    while isinstance(network, (OptimizedModule, DistributedDataParallel)):
        network = network._orig_mod if isinstance(network, OptimizedModule) else network.module
    return bool(getattr(network, 'use_ctx', False))


class ASCPredictor(nnUNetPredictor):
    # must match the context the network was trained with (ASCDataLoader)
    context_crop_size = CONTEXT_CROP_SIZE
    context_factor = CONTEXT_FACTOR

    def get_window_center(self, slicer, pad_below: Sequence[int]) -> List[int]:
        """center of a sliding window (slicer in padded coordinates) in unpadded image coordinates"""
        return [int(s.start - p + ps // 2) for s, p, ps in
                zip(slicer[1:], pad_below, self.configuration_manager.patch_size)]

    @torch.inference_mode()
    def _internal_maybe_mirror_and_predict(self, x: torch.Tensor, ctx: torch.Tensor = None) -> torch.Tensor:
        if ctx is None:
            return super()._internal_maybe_mirror_and_predict(x)
        mirror_axes = self.allowed_mirroring_axes if self.use_mirroring else None
        prediction = self.network(x, ctx)

        if mirror_axes is not None:
            # check for invalid numbers in mirror_axes
            # x should be 5d for 3d images and 4d for 2d. so the max value of mirror_axes cannot exceed len(x.shape) - 3
            assert max(mirror_axes) <= x.ndim - 3, 'mirror_axes does not match the dimension of the input!'

            mirror_axes = [m + 2 for m in mirror_axes]
            axes_combinations = [
                c for i in range(len(mirror_axes)) for c in itertools.combinations(mirror_axes, i + 1)
            ]
            for axes in axes_combinations:
                # the context crop is centred on the window: flip both about their centers
                prediction += torch.flip(self.network(torch.flip(x, axes), torch.flip(ctx, axes)), axes)
            prediction /= (len(axes_combinations) + 1)
        return prediction

    @torch.inference_mode()
    def _internal_predict_sliding_window_return_logits(self,
                                                       data: torch.Tensor,
                                                       slicers,
                                                       do_on_device: bool = True,
                                                       context: torch.Tensor = None,
                                                       pad_below: Sequence[int] = None
                                                       ):
        if context is None:
            return super()._internal_predict_sliding_window_return_logits(data, slicers, do_on_device)
        predicted_logits = n_predictions = prediction = gaussian = workon = workon_ctx = None
        results_device = self.device if do_on_device else torch.device('cpu')

        def producer(d, slh, q):
            for s in slh:
                ctx = crop_context(context, self.get_window_center(s, pad_below), self.context_crop_size,
                                   self.context_factor)[None]
                q.put((torch.clone(d[s][None], memory_format=torch.contiguous_format).to(self.device),
                       ctx.to(self.device), s))
            q.put('end')

        try:
            empty_cache(self.device)

            # move data to device
            if self.verbose:
                print(f'move image to device {results_device}')
            data = data.to(results_device)
            queue = Queue(maxsize=2)
            t = Thread(target=producer, args=(data, slicers, queue))
            t.start()

            # preallocate arrays
            if self.verbose:
                print(f'preallocating results arrays on device {results_device}')
            predicted_logits = torch.zeros((self.label_manager.num_segmentation_heads, *data.shape[1:]),
                                           dtype=torch.half,
                                           device=results_device)
            n_predictions = torch.zeros(data.shape[1:], dtype=torch.half, device=results_device)

            if self.use_gaussian:
                gaussian = compute_gaussian(tuple(self.configuration_manager.patch_size), sigma_scale=1. / 8,
                                            value_scaling_factor=10,
                                            device=results_device)
            else:
                gaussian = 1

            if not self.allow_tqdm and self.verbose:
                print(f'running prediction: {len(slicers)} steps')

            with tqdm(desc=None, total=len(slicers), disable=not self.allow_tqdm) as pbar:
                while True:
                    item = queue.get()
                    if item == 'end':
                        queue.task_done()
                        break
                    workon, workon_ctx, sl = item
                    prediction = self._internal_maybe_mirror_and_predict(workon, workon_ctx)[0].to(results_device)

                    if self.use_gaussian:
                        prediction *= gaussian
                    predicted_logits[sl] += prediction
                    n_predictions[sl[1:]] += gaussian
                    queue.task_done()
                    pbar.update()
            queue.join()

            # predicted_logits /= n_predictions
            torch.div(predicted_logits, n_predictions, out=predicted_logits)
            # check for infs
            if torch.any(torch.isinf(predicted_logits)):
                raise RuntimeError('Encountered inf in predicted array. Aborting... If this problem persists, '
                                   'reduce value_scaling_factor in compute_gaussian or increase the dtype of '
                                   'predicted_logits to fp32')
        except Exception as e:
            del predicted_logits, n_predictions, prediction, gaussian, workon, workon_ctx
            empty_cache(self.device)
            empty_cache(results_device)
            raise e
        return predicted_logits

    @torch.inference_mode()
    def predict_sliding_window_return_logits(self, input_image: torch.Tensor) \
            -> Union[np.ndarray, torch.Tensor]:
        if not network_uses_context(self.network):
            return super().predict_sliding_window_return_logits(input_image)
        assert isinstance(input_image, torch.Tensor)
        self.network = self.network.to(self.device)
        self.network.eval()

        empty_cache(self.device)

        assert input_image.ndim == 4, 'input_image must be a 4D np.ndarray or torch.Tensor (c, x, y, z)'
        assert len(self.configuration_manager.patch_size) == 3, 'ASCPredictor only supports 3D configurations'

        # context of the whole case, from the preprocessed and still unpadded image. Kept on the device of the input
        # (CPU in nnU-Net), every window crop is moved to self.device by the producer thread
        context = make_context(input_image, self.context_factor)

        # Autocast can be annoying
        # If the device_type is 'cpu' then it's slow as heck on some CPUs (no auto bfloat16 support detection)
        # and needs to be disabled.
        # If the device_type is 'mps' then it will complain that mps is not implemented, even if enabled=False
        # is set. Whyyyyyyy. (this is why we don't make use of enabled=False)
        # So autocast will only be active if we have a cuda device.
        with torch.autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():

            if self.verbose:
                print(f'Input shape: {input_image.shape}')
                print("step_size:", self.tile_step_size)
                print("mirror_axes:", self.allowed_mirroring_axes if self.use_mirroring else None)

            # if input_image is smaller than tile_size we need to pad it to tile_size.
            data, slicer_revert_padding = pad_nd_image(input_image, self.configuration_manager.patch_size,
                                                       'constant', {'value': 0}, True,
                                                       None)
            # position of the unpadded image in the padded one, needed for the window centers
            pad_below = [s.start for s in slicer_revert_padding[1:]]

            slicers = self._internal_get_sliding_window_slicers(data.shape[1:])

            if self.perform_everything_on_device and self.device != 'cpu':
                # we need to try except here because we can run OOM in which case we need to fall back to CPU as a results device
                try:
                    predicted_logits = self._internal_predict_sliding_window_return_logits(
                        data, slicers, self.perform_everything_on_device, context, pad_below)
                except RuntimeError:
                    print(
                        'Prediction on device was unsuccessful, probably due to a lack of memory. Moving results arrays to CPU')
                    empty_cache(self.device)
                    predicted_logits = self._internal_predict_sliding_window_return_logits(
                        data, slicers, False, context, pad_below)
            else:
                predicted_logits = self._internal_predict_sliding_window_return_logits(
                    data, slicers, self.perform_everything_on_device, context, pad_below)

            empty_cache(self.device)
            # revert padding
            predicted_logits = predicted_logits[(slice(None), *slicer_revert_padding[1:])]
        return predicted_logits


def predict_entry_point():
    """nnUNetv2_predict with ASCPredictor (same arguments, see nnUNetv2_predict -h)"""
    import nnunetv2.inference.predict_from_raw_data as predict_from_raw_data
    # nnU-Net's entry point instantiates the predictor through its module level name
    original_predictor_class = predict_from_raw_data.nnUNetPredictor
    predict_from_raw_data.nnUNetPredictor = ASCPredictor
    try:
        predict_from_raw_data.predict_entry_point()
    finally:
        predict_from_raw_data.nnUNetPredictor = original_predictor_class


if __name__ == '__main__':
    predict_entry_point()
