"""A description of every element type and its options, for ``flight-replay hud elements``.

Option help is the comment written after each option in the element's
``Options`` class, so the source stays the one place it is written.
"""

from __future__ import annotations

import inspect
import re
from typing import Any

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

import flight_replay.hud.elements  # noqa: F401  (registers the built-in elements)
from flight_replay.hud.elements.base import REGISTRY, Element, Options

# an option line with a trailing comment; a "#" inside a value (a colour) does not start one
_OPTION_LINE = re.compile(r"^\s+(\w+)\s*:.*?\s#\s+(.+)$")


def _comments(options: type[BaseModel]) -> dict[str, str]:
    """Trailing comments of option lines, the nearest class definition first."""
    out: dict[str, str] = {}
    for cls in options.__mro__:
        if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
            continue
        if cls in (BaseModel, Options):
            continue
        try:
            lines = inspect.getsource(cls).splitlines()
        except (OSError, TypeError):
            continue
        for line in lines:
            m = _OPTION_LINE.match(line)
            if m and m.group(1) not in out:
                out[m.group(1)] = m.group(2).strip()
    return out


def _type_name(annotation: Any) -> str:
    text = getattr(annotation, "__name__", None) if not hasattr(annotation, "__args__") else None
    text = text or str(annotation)
    return text.replace("typing.", "").replace("NoneType", "None")


def describe_options(model: type[BaseModel]) -> list[dict[str, Any]]:
    """Name (as written in a file), type, default and help of every option of
    a pydantic model whose option lines end in a comment."""
    comments = _comments(model)
    options = []
    for name, field in model.model_fields.items():
        if field.default is not PydanticUndefined:
            default = field.default
        elif field.default_factory is not None:
            default = "(built in; see the source)"
            try:
                value = field.default_factory()
            except TypeError:
                value = None
            if isinstance(value, list | tuple | dict | str | int | float):
                default = value
            elif isinstance(value, BaseModel):  # a table of its own, listed separately
                table = re.match(r"\[[\w.]+\]", comments.get(name) or "")
                default = f"(see {table.group()})" if table else "(a table of its own)"
        else:
            default = "(required)"
        options.append(
            {
                "name": field.alias or name,
                "type": _type_name(field.annotation),
                "default": default,
                "help": comments.get(name) or field.description or "",
            }
        )
    return options


def describe(cls: type[Element]) -> dict[str, Any]:
    doc = inspect.getdoc(cls) or ""
    options = describe_options(cls.Options)
    needs = cls.__dict__.get("needs", getattr(cls, "needs", ()))
    needs = list(needs) if isinstance(needs, tuple) else ["(set by the options)"]
    return {
        "type": cls.name,
        "summary": " ".join(doc.split("\n\n")[0].split()),
        "needs": needs,
        "module": cls.__module__,
        "options": options,
    }


def catalogue() -> list[dict[str, Any]]:
    """Every registered element type, built in and loaded from extensions."""
    return [describe(REGISTRY[name]) for name in sorted(REGISTRY)]
