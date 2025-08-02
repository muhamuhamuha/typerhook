import inspect
import functools as ft
from operator import itemgetter

import typerhook.utils as utils

from typing import Any, Callable, NoReturn, Optional, Sequence


__all__ = ["defaultparams"]


def defaultparams(extra: Callable, *, drop: Optional[Sequence[str]] = None) -> Callable | NoReturn:
    """
    Append extra parameters to a Typer command.
    """
    def wrapper(command: Callable) -> Callable:
        nonlocal drop
        drop = drop or []
  
        s0 = inspect.signature(extra)
        s1 = inspect.signature(command)
        s2 = utils._combine_signatures(s1, s0, drop = drop)

        # correct dispatch with variadic args and po parameters would be more tricky.
        # don't konw if we have such use cases with typer.
        assert not any(
          p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            for p in s2.parameters.values()
        )

        n0 = list(p.name for p in s0.parameters.values() if p.name not in drop)
        n1 = list(p.name for p in s1.parameters.values())

        # Handle single parameter case for itemgetter
        if len(n0) == 1:
            a0 = lambda args: (args[n0[0]],)
        elif len(n0) > 1:
            a0 = itemgetter(*n0)
        else:
            a0 = lambda _: ()

        if len(n1) == 1:
            a1 = lambda args: (args[n1[0]],)
        elif len(n1) > 1:
            a1 = itemgetter(*n1)
        else:
            a1 = lambda args: ()

        @ft.wraps(command)
        def wrapped(*args, **kwargs) -> Any:
            b2 = s2.bind(*args, **kwargs)
            b2.apply_defaults()

            # invoke defaults
            if n0:  # only call if this isn't a subcommand
                extra(**dict(zip(n0, a0(b2.arguments))))

            # invoke decorated command
            return command(**dict(zip(n1, a1(b2.arguments))))

        setattr(wrapped, '__signature__', s2)
        return wrapped

    return wrapper

