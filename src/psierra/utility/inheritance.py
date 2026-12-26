from __future__ import annotations

from collections.abc import Iterable


def is_batched_method_current(cls: type, batched: str, singles: Iterable[str]) -> bool:
    """
    True if the method ``batched`` of ``cls`` still reproduces its one-at-a-time counterparts ``singles``.

    A batched method is a second implementation of the same formula. If a subclass or mixin
    overrides only a one-at-a-time method, the inherited batched method silently belongs to the old
    formula. So the class that provides ``batched`` must be, or derive from, the class that
    provides each of ``singles`` (first definition in the method resolution order).

    Parameters:
    -----------
    cls : type
    batched : str
        Name of the batched method; False if ``cls`` does not have it.
    singles : Iterable[str]
        Names of the methods it depends on; names that ``cls`` does not have are ignored.
    """

    def owner(name: str) -> type | None:
        return next((c for c in cls.__mro__ if name in vars(c)), None)

    provider = owner(batched)
    owners = (owner(single) for single in singles)
    return provider is not None and all(c is None or issubclass(provider, c) for c in owners)
