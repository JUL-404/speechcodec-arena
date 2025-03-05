"""Registry so benchmarks can say `get_codec("encodec-24k")`."""
from __future__ import annotations

from typing import Callable, Dict, List

from .codecs.base import BaseCodec

_REGISTRY: Dict[str, Callable[..., BaseCodec]] = {}


def register_codec(name: str):
    def deco(cls_or_fn):
        if name in _REGISTRY:
            raise KeyError(f"codec '{name}' already registered")
        _REGISTRY[name] = cls_or_fn
        return cls_or_fn
    return deco


def get_codec(name: str, **kw) -> BaseCodec:
    if name not in _REGISTRY:
        raise KeyError(f"unknown codec '{name}'. available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kw)


def list_codecs() -> List[str]:
    return sorted(_REGISTRY)
