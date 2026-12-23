from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import torch.profiler as profiler
from pydantic import NonNegativeInt

from clinicadl.utils.config import ObjectConfig
from clinicadl.utils.objects import HasConfig

from ..base import Callback

if TYPE_CHECKING:
    from clinicadl.io.maps import Maps
    from clinicadl.train import ComputationalConfig, TrainerState


class ProfilerCallbackConfig(ObjectConfig["ProfilerCallback"]):
    """Config class for ``ProfilerCallback``."""

    num_measurements: NonNegativeInt
    warmup_iterations: NonNegativeInt
    epoch_idx: Optional[NonNegativeInt]
    with_stack: bool

    @classmethod
    def _get_class(cls):
        return ProfilerCallback


class ProfilerCallback(Callback, HasConfig[ProfilerCallbackConfig]):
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

    .. admonition:: How to read the outputs of `ProfilerCallback`
        :class: note

        1. Install ClinicaDL with ``pip install "clinicadl[tensorboard]"`` (or ``poetry install --extras tensorboard``) to install `TensorBoard <https://www.tensorflow.org/tensorboard?hl=fr>`_
           for PyTorch as well.

        2. Run ``tensorboard --logdir <profiler-dir>`` where ``<profiler-dir>`` is the directory with the traces (``.../logs/profiler``).

        3. Open the URL return by TensorBoard (``http://localhost:...``).

        The names of the trace files should look like ``<hostname>_<process_id>.<timestamp>.pt.trace.json``, with ``<timestamp>`` in :wikipedia:`Unix time <Unix_time>`. To convert ``<timestamp>`` to
        common time, you can use `this tool <https://www.epochconvert.com/en/>`_.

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
        The epoch that should be measured when training. By default, the second epoch will be measured, so ``epoch_idx=None`` is equivalent to ``epoch_idx=2``.\n
        When profiling in :py:meth:`Trainer.validate <clinicadl.train.Trainer.validate>` or :py:meth:`Trainer.test <clinicadl.train.Trainer.test>`,
        this parameter is not considered.

        .. important::
            It is not recommended to measure the first epoch.

    with_stack : bool, default=False
        Record source information (file and line number) for the operations.

        .. tip::
            There may be a small overhead when ``with_stack=True``.
    """

    _config_type = ProfilerCallbackConfig

    def __init__(
        self,
        num_measurements: int = 10,
        warmup_iterations: int = 5,
        epoch_idx: Optional[int] = None,
        with_stack: bool = False,
    ):
        self.config = self._config_type(
            num_measurements=num_measurements,
            warmup_iterations=warmup_iterations,
            with_stack=with_stack,
            epoch_idx=epoch_idx,
        )
        self.prof: Optional[profiler.profile] = None
        self.profile = False
        self._epoch_idx = self.config.epoch_idx
        self._computational: Optional[ComputationalConfig] = None

    def on_train_start(
        self,
        *,
        maps: Maps,
        state: TrainerState,
        computational: ComputationalConfig,
        **kwargs,
    ):
        if self.config.epoch_idx is None:
            self._epoch_idx = 2

        self._init_profiler(
            computational,
            traces_path=maps.training.splits[state.split_idx].logs.profiler
            / "training",
        )

        self._computational = computational

    def on_resume(
        self,
        *,
        maps: Maps,
        state: TrainerState,
        computational: ComputationalConfig,
        **kwargs,
    ):
        return self.on_train_start(maps=maps, state=state, computational=computational)

    def on_epoch_start(self, *, state: TrainerState, **kwargs):
        if state.current_epoch == self._epoch_idx:
            self._start()

    def on_epoch_end(self, **kwargs):
        self._stop()

    def on_validation_start(
        self,
        *,
        maps: Maps,
        state: TrainerState,
        **kwargs,
    ):
        if self.profile:
            self._stop()
            self._init_profiler(
                self._computational,
                traces_path=maps.training.splits[state.split_idx].logs.profiler
                / "validation",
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
            traces_path=maps.training.splits[state.split_idx].logs.profiler
            / "validation",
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
            .logs.profiler
            / "test",
        )

        self._start()

    def on_test_end(self, **kwargs):
        self._stop()

    def on_batch_end(self, **kwargs):
        if self.profile:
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
                warmup=self.config.warmup_iterations,
                active=self.config.num_measurements,
                repeat=1,
                skip_first=0,
                skip_first_wait=0,
            ),
            on_trace_ready=profiler.tensorboard_trace_handler(traces_path),
            profile_memory=True,
            record_shapes=False,
            with_stack=self.config.with_stack,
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

    def __deepcopy__(self, memo):
        """
        Override the default deepcopy because profiler results cannot be deepcopied.
        """
        cls = self.__class__
        new_obj = cls.__new__(cls)

        memo[id(self)] = new_obj

        for key, value in self.__dict__.items():
            if key != "prof":
                setattr(new_obj, key, copy.deepcopy(value, memo))

        return new_obj
