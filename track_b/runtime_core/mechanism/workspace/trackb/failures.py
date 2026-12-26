"""Explicit failure ownership; never infer SUT failures from exception text."""


class SystemFailure(RuntimeError):
    """The tested service explicitly reported a native execution failure."""


class SystemToolError(SystemFailure, ValueError):
    """The tested system invoked a tool outside the advertised call contract."""
