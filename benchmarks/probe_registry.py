from __future__ import annotations

from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    pass

ProbeFunction = Callable[..., Any]

_REGISTRY: dict[str, ProbeFunction] = {}


def register_probe(name: str) -> Callable[[ProbeFunction], ProbeFunction]:
    def decorator(func: ProbeFunction) -> ProbeFunction:
        _REGISTRY[name] = func
        return func
    return decorator


def get_probe(name: str) -> ProbeFunction:
    if name not in _REGISTRY:
        raise KeyError(f"unknown probe: {name}")
    return _REGISTRY[name]


def list_probes() -> tuple[str, ...]:
    return tuple(_REGISTRY.keys())
