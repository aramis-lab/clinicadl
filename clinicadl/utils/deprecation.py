import warnings
from functools import wraps
from inspect import signature
from typing import Callable, Optional, ParamSpec, TypeVar

Param = ParamSpec("Param")
RetType = TypeVar("RetType")


def _has_positional_args(func: Callable, args: tuple) -> bool:
    """Return whether args contain arguments beyond an optional bound receiver for methods."""
    parameters = tuple(signature(func).parameters)
    if parameters and parameters[0] in ("self", "cls"):
        return len(args) > 1
    return bool(args)


def deprecated_arg(
    arg_name: str, message: Optional[str] = None
) -> Callable[[Callable[Param, RetType]], Callable[Param, RetType]]:
    """
    Builds a decorator that raises :py:class:`DeprecationWarning` when a deprecated argument is used.

    Parameters
    ----------
    arg_name : str
        The deprecated parameter.
    message : Optional[str], default=None
        A potential warning message.

    Returns
    -------
    Callable[[Callable[Param, RetType]], Callable[Param, RetType]]
        The decorator.
    """

    def decorator(func: Callable[Param, RetType]) -> Callable[Param, RetType]:
        @wraps(func)
        def wrapper(*args, **kwargs):
            if arg_name in kwargs:
                warnings.warn(
                    message
                    or f"Argument {arg_name} is deprecated. It will be removed in a future release.",
                    DeprecationWarning,
                    stacklevel=2,  # So that the warning points to the decorated function.
                )
            return func(*args, **kwargs)

        return wrapper

    return decorator


def deprecated_positional_args(
    message: Optional[str] = None,
) -> Callable[[Callable[Param, RetType]], Callable[Param, RetType]]:
    """
    Builds a decorator that raises :py:class:`DeprecationWarning` when a positional argument is used.

    Parameters
    ----------
    message : Optional[str], default=None
        A potential warning message.

    Returns
    -------
    Callable[[Callable[Param, RetType]], Callable[Param, RetType]]
        The decorator.
    """

    def decorator(func: Callable[Param, RetType]) -> Callable[Param, RetType]:
        @wraps(func)
        def wrapper(*args, **kwargs):
            if _has_positional_args(func, args):
                warnings.warn(
                    message
                    or "Positional arguments are deprecated. They will be removed in a future release.",
                    DeprecationWarning,
                    stacklevel=2,  # So that the warning points to the decorated function.
                )
            return func(*args, **kwargs)

        return wrapper

    return decorator
