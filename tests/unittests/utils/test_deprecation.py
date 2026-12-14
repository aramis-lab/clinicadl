import warnings

import pytest

from clinicadl.utils.deprecation import (
    deprecated_arg,
    deprecated_positional_args,
)


def test_deprecated_arg_warns_with_default_message():
    @deprecated_arg("old")
    def add(old=0, new=0):
        return old + new

    with pytest.warns(
        DeprecationWarning,
        match="Argument old is deprecated",
    ):
        assert add(old=1, new=2) == 3


def test_deprecated_arg_warns_with_custom_message_and_preserves_metadata():
    @deprecated_arg("old", "Use new instead.")
    def add(old: int = 0, new: int = 0) -> int:
        """Add values."""
        return old + new

    with pytest.warns(DeprecationWarning, match="Use new instead"):
        assert add(old=1) == 1

    assert add.__name__ == "add"
    assert add.__doc__ == "Add values."


def test_deprecated_arg_does_not_warn_without_keyword_argument():
    @deprecated_arg("old")
    def add(new=0):
        return new

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert add(new=2) == 2


def test_deprecated_positional_args_warns_for_function():
    @deprecated_positional_args()
    def add(left: int, right: int) -> int:
        """Add values."""
        return left + right

    with pytest.warns(
        DeprecationWarning,
        match="Positional arguments are deprecated",
    ):
        assert add(1, 2) == 3

    assert add.__name__ == "add"
    assert add.__doc__ == "Add values."


def test_deprecated_positional_args_supports_custom_message():
    @deprecated_positional_args("Pass arguments by keyword.")
    def add(left, right):
        return left + right

    with pytest.warns(DeprecationWarning, match="Pass arguments by keyword"):
        assert add(1, right=2) == 3


def test_deprecated_positional_args_does_not_warn_without_positional_args():
    @deprecated_positional_args("Pass arguments by keyword.")
    def add(left, right):
        return left + right

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert add(left=1, right=2) == 3


def test_deprecated_positional_args_does_not_warn_for_method_keyword_call():
    class Calculator:
        @deprecated_positional_args()
        def add(self, left, right):
            return left + right

    calculator = Calculator()

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert calculator.add(left=1, right=2) == 3

    with pytest.warns(DeprecationWarning, match="Positional arguments are deprecated"):
        assert calculator.add(1, right=2) == 3
