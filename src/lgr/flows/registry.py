"""
Flow registry — register and look up predefined flow classes by name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lgr.flows.base import FlowBase

_FLOW_REGISTRY: dict[str, type[FlowBase]] = {}


def register_flow(cls: type[FlowBase]) -> type[FlowBase]:
    """Class decorator that registers a flow in the global registry.

    Parameters
    ----------
    cls : type[FlowBase]
        The flow class to register.  Its ``name`` property value is used
        as the lookup key.

    Returns
    -------
    type[FlowBase]
        The same class, unmodified.

    Examples
    --------
    >>> @register_flow
    ... class MyFlow(FlowBase):
    ...     name = "my_flow"
    ...     ...
    """
    # Prefer the private class attribute ``_name`` that backs the property.
    # Fall back to the class name in lowercase.
    key = getattr(cls, "_name", None)
    if not isinstance(key, str):
        key = cls.__name__.lower()
    _FLOW_REGISTRY[key] = cls
    return cls


def get_flow(name: str) -> type[FlowBase]:
    """Look up a registered flow class by name.

    Raises
    ------
    KeyError
        If *name* is not registered.
    """
    return _FLOW_REGISTRY[name.lower()]


def registered_flows() -> list[str]:
    """Return a sorted list of all registered flow names."""
    return sorted(_FLOW_REGISTRY)
