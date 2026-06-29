from __future__ import annotations

from typing import Any, Callable, Dict, TypeVar

T = TypeVar("T")


class Registry:
    def __init__(self, name: str) -> None:
        self.name = name
        self._items: Dict[str, Any] = {}

    def register(self, key: str) -> Callable[[T], T]:
        def decorator(obj: T) -> T:
            if key in self._items:
                raise KeyError(f"{self.name} registry already has key {key!r}")
            self._items[key] = obj
            return obj

        return decorator

    def get(self, key: str) -> Any:
        try:
            return self._items[key]
        except KeyError as exc:
            known = ", ".join(sorted(self._items)) or "<empty>"
            raise KeyError(f"Unknown {self.name} key {key!r}; known: {known}") from exc

    def build(self, spec: dict[str, Any], **extra: Any) -> Any:
        if "type" not in spec:
            raise ValueError(f"{self.name} spec requires a 'type' field")
        spec = dict(spec)
        kind = spec.pop("type")
        cls_or_fn = self.get(kind)
        spec.update(extra)
        return cls_or_fn(**spec)

    def keys(self) -> list[str]:
        return sorted(self._items)
