from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from copy import copy, deepcopy
from typing import Optional, Self, Sequence, TypeVar

from pydantic import Field, field_validator

from clinicadl.utils.config import ObjectConfig
from clinicadl.utils.deprecation import (
    deprecated_arg,
    deprecated_positional_args,
)
from clinicadl.utils.objects import HasConfig

from .base import Callback, Event
from .factory import get_callback_from_dict
from .implemented import (
    ChecksCallback,
    ConfigSaverCallback,
    LoggerCallback,
    MetricsSaverCallback,
    ModelCheckpointCallback,
    MonitorCallback,
    TrainingCheckpointCallback,
    TrainingLossCallback,
)

T = TypeVar("T")


def _named_callbacks(callbacks: Sequence[Callback]) -> dict[str, Callback]:
    """Assigns unique names to callbacks passed without explicit names."""
    named_callbacks = {}
    counts = Counter()
    for callback in callbacks:
        base_name = type(callback).__name__
        count = counts[base_name]
        name = base_name if count == 0 else f"{base_name}_{count}"
        counts[base_name] = count + 1
        named_callbacks[name] = callback
    return named_callbacks


def _read_callbacks(
    callbacks: list[Callback] | dict[str, Callback],
) -> dict[str, Callback]:
    """Reads named callbacks and supports callback lists from older MAPS files (before version 2.1.0)."""
    if isinstance(callbacks, list):
        return _named_callbacks(
            [get_callback_from_dict(callback) for callback in callbacks]
        )
    return {
        name: get_callback_from_dict(callback) for name, callback in callbacks.items()
    }


FIRST_LAST = [LoggerCallback]
FIRST = [
    ChecksCallback,
    ConfigSaverCallback,
    MonitorCallback,
]
LAST = [TrainingCheckpointCallback]
ONLY_ONE = [
    LoggerCallback,
    ChecksCallback,
    ConfigSaverCallback,
    MonitorCallback,
    TrainingLossCallback,
    TrainingCheckpointCallback,
    MetricsSaverCallback,
]


class CallbacksHandlerConfig(ObjectConfig["CallbacksHandler"]):
    """
    To check the callbacks passed by the user.
    """

    callbacks: dict[str, Callback] = Field(
        json_schema_extra={"reader": _read_callbacks}
    )

    @field_validator("callbacks", mode="after")
    @classmethod
    def _check_duplicate(cls, callbacks: dict[str, Callback]) -> dict[str, Callback]:
        """
        Checks unwanted duplicates.
        """
        counts = Counter(type(callback) for callback in callbacks.values())
        for callback in ONLY_ONE:
            if counts.get(callback, 0) > 1:
                raise ValueError(f"You cannot pass more than one {callback}")

        return callbacks

    def add_callbacks(self, callbacks: Mapping[str, Callback]) -> None:
        """
        Adds new callbacks.

        Parameters
        ----------
        callbacks : Mapping[str, Callback]
            The named :py:class:`Callbacks <clinicadl.callbacks.Callback` to add.
        """
        duplicates = set(callbacks).intersection(self.callbacks)
        if duplicates:
            raise ValueError(
                f"A callback named '{sorted(duplicates)[0]}' already exists!"
            )
        self.callbacks = self.callbacks | dict(callbacks)

    @classmethod
    def _get_class(cls):
        return CallbacksHandlerConfig


def _reorder(
    input_list: list[T], order: list[type], unordered_at_the_end: bool
) -> None:
    """
    Reorders elements according to their types and the order given in 'order'. If unordered_at_the_end=True, all the elements whose
    types are not in ordered will stay in the same order but at the end; otherwise, they will stay in the same order but at
    the beginning.
    """
    if unordered_at_the_end:
        default_rank = float("inf")
    else:
        default_rank = -float("inf")
    rank = {cls_: i for i, cls_ in enumerate(order)}
    input_list.sort(key=lambda x: rank.get(type(x), default_rank))


class CallbacksHandler(HasConfig[CallbacksHandlerConfig]):
    """
    To handle all the :py:class:`Callbacks <clinicadl.callbacks.Callback>` passed to a :py:class:`~clinicadl.train.Trainer`.

    Note that some callbacks are instantiated by default: :py:class:`~clinicadl.callbacks.LoggerCallback`,
    :py:class:`~clinicadl.callbacks.MonitorCallback`, :py:class:`~clinicadl.callbacks.ModelCheckpointCallback`
    and :py:class:`~clinicadl.callbacks.TrainingCheckpointCallback`. To override them, just pass a new instance.

    .. important:: Order matters!
        The order of the callbacks may determine the order in which callbacks will be called.
        Note, however, that some callbacks have an immutable rank in this order. For example, no matter where you place
        :py:class:`~clinicadl.callbacks.LoggerCallback`, it will be called first to initialize logging and last to
        shutdown logging.

    Parameters
    ----------
    callbacks : Optional[Sequence[Callback]], default=None
        A sequence of :py:class:`Callbacks <clinicadl.callbacks.Callback>`. Callbacks
        passed this way receive unique automatic names.

        .. deprecated:: 2.1.0
            `callbacks` will be removed in 3.0.0. Prefer using keyword arguments to add callbacks (e.g. ``add_callbacks(logger=LoggerCallback(...), monitoring=MonitorCallback(...))``).

    **named_callbacks : Callback
        Callbacks passed as keyword arguments, with each keyword used as its name.
    """

    _config_type = CallbacksHandlerConfig

    @deprecated_arg(
        arg_name="callbacks",
        message="callbacks argument is deprecated since version 2.1.0 and will be removed in version 3.0.0. Prefer using keyword arguments to add callbacks (e.g. add_callbacks(logger=LoggerCallback(...), monitoring=MonitorCallback(...)))",
    )
    @deprecated_positional_args(
        message="Positional arguments are deprecated since version 2.1.0 and will be removed in version 3.0.0. Prefer using keyword arguments to add callbacks (e.g. add_callbacks(logger=LoggerCallback(...), monitoring=MonitorCallback(...)))",
    )
    def __init__(
        self,
        callbacks: Optional[Sequence[Callback]] = None,
        **named_callbacks: Callback,
    ):
        if callbacks is not None and named_callbacks:
            raise ValueError(
                "Pass callbacks either as a sequence or as named keywords."
            )
        elif callbacks is not None:
            named_callbacks = _named_callbacks(callbacks)
        self.config = self._config_type(callbacks=named_callbacks)
        self._all = None  # inputs + defaults + mandatory
        self._with_defaults = None  # inputs + defaults
        self._with_defaults_names = None  # names of inputs + defaults
        self._ordered = None  # inputs + defaults + mandatory, except the ones in self._first_and_last, ordered
        self._first_and_last = None  # callbacks that are always called first and last
        self._complete_callbacks()

    @property
    def user_callbacks(self) -> dict[str, Callback]:
        """The callbacks passed by the user."""
        return self.config.callbacks

    @property
    def callbacks(self) -> list[Callback]:
        """The public callbacks currently in the ``CallbacksHandler``, i.e. the callbacks passed by the user plus the default callbacks."""
        return self._with_defaults

    @property
    def all_callbacks(self) -> list[Callback]:
        """
        The callbacks currently in the ``CallbacksHandler``, including private callbacks
        (mandatory callbacks that are always used by ``ClinicaDL``).
        """
        return self._all

    @classmethod
    def with_minimal_callbacks(cls) -> Self:
        """
        Returns a ``CallbacksHandler`` instance with minimal callback setup.

        Returns
        -------
        Self
            A :py:class:`CallbacksHandler`.
        """
        return cls(
            monitor=MonitorCallback(enabled=False),
            training_chkpt=TrainingCheckpointCallback(enabled=False),
            logger=LoggerCallback(save_logs=False, debug=False, progress_bar=True),
        )

    @deprecated_arg(
        arg_name="callbacks",
        message="callbacks argument is deprecated since version 2.1.0 and will be removed in version 3.0.0. Prefer using keyword arguments to add callbacks (e.g. add_callbacks(logger=LoggerCallback(...), monitoring=MonitorCallback(...)))",
    )
    @deprecated_positional_args(
        message="Positional arguments are deprecated since version 2.1.0 and will be removed in version 3.0.0. Prefer using keyword arguments to add callbacks (e.g. add_callbacks(logger=LoggerCallback(...), monitoring=MonitorCallback(...)))",
    )
    def add_callbacks(
        self,
        callbacks: Optional[Sequence[Callback]] = None,
        **named_callbacks: Callback,
    ) -> None:
        """
        Adds new callbacks.

        Parameters
        ----------
        callbacks : Sequence[Callback]
            The callbacks to add.

            .. deprecated:: 2.1.0
                `callbacks` will be removed in 3.0.0. Prefer using keyword arguments to add callbacks (e.g. ``add_callbacks(logger=LoggerCallback(...), monitoring=MonitorCallback(...))``).

        **named_callbacks: Callback
            The callbacks to add, with their names.
        """
        if callbacks is not None and named_callbacks:
            raise ValueError(
                "Pass callbacks either as a sequence or as named keywords."
            )
        if callbacks is not None:
            named_callbacks = _named_callbacks(callbacks)
            existing_names = set(self.config.callbacks)
            unique_callbacks = {}
            for name, callback in named_callbacks.items():
                base_name = name
                suffix = 1
                while name in existing_names or name in unique_callbacks:
                    name = f"{base_name}_{suffix}"
                    suffix += 1
                unique_callbacks[name] = callback
            named_callbacks = unique_callbacks
        self.config.add_callbacks(named_callbacks)
        self._complete_callbacks()

    def subset(self, callbacks: Sequence[str]) -> CallbacksHandler:
        """
        Creates a new handler containing only a subset of callbacks.

        Parameters
        ----------
        callbacks : Sequence[str]
            The names of callbacks to keep.

        Returns
        -------
        CallbacksHandler
            The new handler.
        """
        for callback in callbacks:
            if callback not in (callback_names := self.user_callbacks.keys()):
                raise KeyError(
                    f"'{callback}' not found in the callbacks! "
                    f"Callbacks are: {callback_names}"
                )

        subset = CallbacksHandler(
            **{name: deepcopy(self.config.callbacks[name]) for name in callbacks}
        )

        return subset

    def call_event(self, event: str | Event, **kwargs) -> None:
        """
        Call a specific event method on all callbacks
        (see :py:class:`~clinicadl.callbacks.Callback` to get
        the list of the events).

        Parameters
        ----------
        event : str | Event
            Name of the event to call (e.g. ``"on_train_start"``).
        kwargs : Any
            Keyword arguments that will be passed to the methods
            associated to this event.
        """
        event = Event(event).value

        is_start_event = (
            event.endswith("start") or event.endswith("init") or event == Event.RESUME
        )
        is_end_event = event.endswith("end") or event == Event.EXCEPTION
        assert is_start_event or is_end_event

        if is_start_event:
            for callback in self._first_and_last:
                getattr(callback, event)(**kwargs)

        for callback in self._ordered:
            getattr(callback, event)(**kwargs)

        if is_end_event:
            for callback in self._first_and_last[::-1]:
                getattr(callback, event)(**kwargs)

    def _complete_callbacks(self) -> None:
        """
        Completes the callbacks passed by the user with the mandatory
        and default callbacks, and orders the callbacks.
        """
        callbacks = list(self.config.callbacks.values())
        self._add_defaults(callbacks)
        self._reorder(callbacks)
        self._with_defaults = copy(callbacks)
        self._add_mandatory(callbacks)
        self._all = copy(callbacks)
        self._reorder(callbacks)
        self._ordered = [
            callback for callback in callbacks if type(callback) not in FIRST_LAST
        ]
        self._first_and_last = [
            callback for callback in callbacks if type(callback) in FIRST_LAST
        ]

    @classmethod
    def _add_mandatory(cls, callbacks: list[Callback]) -> None:
        """
        Adds the mandatory callbacks.
        """
        for callback in cls._get_mandatory():
            if not any(isinstance(cb, type(callback)) for cb in callbacks):
                callbacks.append(callback)

    @classmethod
    def _add_defaults(cls, callbacks: list[Callback]) -> None:
        """
        Adds the default callbacks.
        """
        for callback in cls._get_default():
            if not any(type(x) is type(callback) for x in callbacks):
                callbacks.append(callback)

    @staticmethod
    def _reorder(callbacks: list[Callback]) -> None:
        """
        Reorders the callbacks.
        """
        _reorder(callbacks, FIRST, unordered_at_the_end=True)
        _reorder(callbacks, FIRST_LAST, unordered_at_the_end=True)
        _reorder(callbacks, LAST, unordered_at_the_end=False)

    @staticmethod
    def _get_default() -> list[Callback]:
        return [
            LoggerCallback(),
            MonitorCallback(),
            ModelCheckpointCallback(save_last=True),
            TrainingCheckpointCallback(),
        ]

    @staticmethod
    def _get_mandatory() -> list[Callback]:
        return [
            ChecksCallback(),
            ConfigSaverCallback(),
            TrainingLossCallback(),
            MetricsSaverCallback(),
        ]

    @classmethod
    def _from_config(cls: type[Self], config: CallbacksHandlerConfig) -> Self:
        """To create the object from the associated config."""
        return cls(**config.to_raw_dict()["callbacks"])
