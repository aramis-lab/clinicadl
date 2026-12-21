from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

import torch.profiler as profiler

from ..base import Callback

if TYPE_CHECKING:
    from clinicadl.io.maps import Maps
    from clinicadl.train import ComputationalConfig, TrainerState


class ProfilerCallback(Callback):
    """
    To collect performance metrics using :torch:`PyTorch's Profiler <profiler.html#torch-profiler>`.

    Profiling is performed only **during one epoch**. The number of iterations to measure can be set via ``num_measurements``.
    During a training phase, the training and validation steps are measured ``num_measurements`` times separately, which leads
    to two traces.

    The profiler can also be used when :py:meth:`Trainer.validate <clinicadl.train.Trainer.validate>` or :py:meth:`Trainer.test <clinicadl.train.Trainer.test>`
    are called.

    The output traces can be found in the :py:class:`~clinicadl.io.maps.Maps` directory.

    .. admonition:: Difference with :py:class:`~clinicadl.callbacks.MonitorCallback`
        :class: note
        Both callbacks can measure performance metrics during training. ``ProfilerCallback`` is probably more accurate and is much more detailed, but there's a bigger overhead. We recommend
        using ``MonitorCallback`` unless you want to debug, in which case ``ProfilerCallback`` is more appropriate.

    Parameters
    ----------
    num_measurements : int, default=50
        Number of iteration steps (i.e. number of batch processing steps) to profile.

        .. important::
            We recommend not measuring too many iterations, otherwise computing speed could be significantly affected.
            A dozen of iterations should be enough to profile your training.

    warmup_iterations : int, default=10
        Number of iteration step to wait before actually starting the measurements.

        .. important::
            It is highly recommended to perform warmup, otherwise the first measurements may be misleading.

    epoch_idx : Optional[int], default=None
        The epoch that should be measured when training. By default, the second epoch will be measured, so ``epoch_idx=None`` is equivalent to ``epoch_idx=1``.\n
        When profiling in :py:meth:`Trainer.validate <clinicadl.train.Trainer.validate>` or :py:meth:`Trainer.test <clinicadl.train.Trainer.test>`,
        this parameter is not considered.

        .. important::
            It is not recommended to measure the first epoch.

    with_stack : bool, default=False
        Record source information (file and line number) for the operations.

        .. tip::
            There may be a small overhead when ``with_stack=True``.
    """

    def __init__(
        self,
        num_measurements: int = 10,
        warmup_iterations: int = 5,
        epoch_idx: Optional[int] = None,
        with_stack: bool = False,
    ):
        self.num_measurements = num_measurements
        self.warmup_iterations = warmup_iterations
        self.with_stack = with_stack
        self.epoch_idx = epoch_idx
        self.prof: Optional[profiler.profile] = None
        self.profile = False

    def on_train_start(
        self,
        *,
        maps: Maps,
        state: TrainerState,
        computational: ComputationalConfig,
        **kwargs,
    ):
        if self.epoch_idx is None:
            self.epoch_idx = 1

        self._init_profiler(
            computational,
            traces_path=maps.training.splits[state.split_idx].logs.profiler,
        )

    def on_epoch_start(self, *, state: TrainerState, **kwargs):
        if state.current_epoch == self.epoch_idx:
            self._start()

    def on_epoch_end(self, **kwargs):
        self._stop()

    def on_validation_start(
        self,
        *,
        maps: Maps,
        state: TrainerState,
        computational: ComputationalConfig,
        **kwargs,
    ):
        if self.profile:
            self._stop()
            self._init_profiler(
                computational,
                traces_path=maps.training.splits[state.split_idx].logs.profiler,
            )
            self._start()

    def on_validate_start(
        self,
        *,
        maps: Maps,
        state: TrainerState,
        computational: ComputationalConfig,
        **kwargs,
    ):
        self._init_profiler(
            computational,
            traces_path=maps.training.splits[state.split_idx].logs.profiler,
        )
        self._start()

    def on_validate_end(self, **kwargs):
        self._stop()

    def on_test_start(
        self,
        *,
        maps: Maps,
        state: TrainerState,
        model_checkpoint: str,
        group_name: str,
        computational: ComputationalConfig,
        **kwargs,
    ):
        split_idx, chkpt = maps.training.read_checkpoint_name(model_checkpoint)
        self._init_profiler(
            computational,
            traces_path=maps.test.groups[group_name]
            .results.splits[split_idx]
            .models[chkpt]
            .logs.profiler,
        )

        self._start()

    def on_test_end(self, **kwargs):
        self._stop()

    def on_batch_end(self, **kwargs):
        self.prof.step()

    def _init_profiler(
        self, computational: ComputationalConfig, traces_path: Path
    ) -> None:
        to_monitor = [profiler.ProfilerActivity.CPU]

        if computational.gpu:
            to_monitor.append(profiler.ProfilerActivity.CUDA)

        self.prof = profiler.profile(
            activities=to_monitor,
            schedule=profiler.schedule(
                wait=1,
                warmup=self.warmup_iterations,
                active=self.num_measurements,
                repeat=1,
                skip_first=0,
                skip_first_wait=0,
            ),
            on_trace_ready=profiler.tensorboard_trace_handler(traces_path),
            profile_memory=True,
            record_shapes=False,
            with_stack=self.with_stack,
            with_flops=False,
            with_modules=False,
        )

    def _start(self):
        self.prof.start()
        self.profile = True

    def _stop(self):
        if self.profile:
            self.prof.stop()
            self.profile = False
