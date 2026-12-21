"""JSON (de)serialisation of `Adhesive` records

Each adhesive lives in one JSON file under `data/<manufacturer>/`.  The JSON mirrors the
dataclass fields; enums are stored as their string values, tuples as lists, and
`None`/empty fields may be omitted.
"""

from __future__ import annotations

import dataclasses
import json
import re
import types
import typing
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from astropy.units import Quantity
from numpy.typing import NDArray  # noqa: F401

from curved_air.adhesives import Adhesive
from curved_air.adhesives.units import parse_unit

DATA_DIR: Path = Path(__file__).parent / "data"


def _is_quantity_json(value: Any) -> bool:  # noqa: ANN401
    return isinstance(value, dict) and set(value) == {"value", "unit"}


def _decode_quantity(value: Any) -> Quantity:  # noqa: ANN401
    if not _is_quantity_json(value):
        raise TypeError(f'expected {{"value": ..., "unit": ...}}, got {value!r}')

    return Quantity(value["value"], parse_unit(value["unit"]))


def _decode(tp: Any, value: Any) -> Any:  # noqa: ANN401
    """
    Recursively convert JSON values into the annotated python type
    """

    if value is None:
        return None

    if isinstance(tp, typing.TypeAliasType):  # e.g. ScalarQuantity -> Quantity
        return _decode(tp.__value__, value)

    origin = typing.get_origin(tp)

    args: tuple[Any, ...] = typing.get_args(tp)

    if tp is Quantity:
        return _decode_quantity(value)

    if origin in (typing.Union, types.UnionType):
        non_none: list[Any] = [
            a.__value__ if isinstance(a, typing.TypeAliasType) else a
            for a in args
            if a is not type(None)
        ]

        if Quantity in non_none and len(non_none) > 1:  # e.g. Quantity | float | str
            return _decode_quantity(value) if _is_quantity_json(value) else value

        return _decode(non_none[0], value)

    if dataclasses.is_dataclass(tp):
        return _from_dict(tp, value)

    if isinstance(tp, type) and issubclass(tp, Enum):
        return tp(value)

    if origin is np.ndarray:
        return np.asarray(value, dtype=float)

    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:  # noqa: PLR2004
            return tuple(_decode(args[0], v) for v in value)
        return tuple(_decode(a, v) for a, v in zip(args, value, strict=True))

    if origin is frozenset:
        return frozenset(_decode(args[0], v) for v in value)

    if origin is dict:
        return {str(k): _decode(args[1], v) for k, v in value.items()}

    if tp is float:
        return float(value)

    return value


def _from_dict(cls: type, data: dict[str, Any]) -> Any:  # noqa: ANN401
    hints: dict[str, Any] = typing.get_type_hints(cls)
    names: set[str] = {f.name for f in dataclasses.fields(cls)}
    unknown: set[str] = set(data) - names

    if unknown:
        raise ValueError(f"{cls.__name__}: unknown field(s) {sorted(unknown)}")

    return cls(**{k: _decode(hints[k], v) for k, v in data.items()})


def _is_empty(v: Any) -> bool:  # noqa: ANN401
    if v is None:
        return True

    if isinstance(v, (tuple, list, dict, frozenset, set)):
        return len(v) == 0

    return False


def _encode(value: Any) -> Any:  # noqa: ANN401
    if isinstance(value, Quantity):
        v = value.value
        v = v.tolist() if isinstance(v, np.ndarray) else float(v)

        return {"value": v, "unit": value.unit.to_string()}

    if isinstance(value, np.ndarray):
        return value.tolist()

    if dataclasses.is_dataclass(value):
        out: dict[str, Any] = {}
        for f in dataclasses.fields(value):
            v = getattr(value, f.name)
            if not _is_empty(v):
                out[f.name] = _encode(v)
        return out

    if isinstance(value, Enum):
        return value.value

    if isinstance(value, frozenset):
        return sorted(_encode(v) for v in value)

    if isinstance(value, (tuple, list)):
        return [_encode(v) for v in value]

    if isinstance(value, dict):
        return {k: _encode(v) for k, v in value.items()}

    return value


_NUM_LIST = re.compile(r"\[\s*(-?[\d.eE+-]+(?:\s*,\s*-?[\d.eE+-]+)*)\s*\]")


_QUANTITY = re.compile(r'\{\s*"value": ([^\n]+),\s*"unit": ("[^"\n]*")\s*\}')


def dumps(data: Any) -> str:  # noqa: ANN401
    """
    Pretty JSON, with number lists and quantities kept on one line
    """

    text: str = json.dumps(data, indent=2, ensure_ascii=False)

    text: str = _NUM_LIST.sub(
        lambda m: "[" + re.sub(r"\s*,\s*", ", ", m.group(1)) + "]", text
    )

    text = _QUANTITY.sub(
        lambda m: '{"value": ' + m.group(1) + ', "unit": ' + m.group(2) + "}", text
    )

    return text + "\n"


def adhesive_from_dict(data: dict[str, Any]) -> Adhesive:
    return _from_dict(Adhesive, data)


def adhesive_to_dict(adhesive: Adhesive) -> dict[str, Any]:
    return _encode(adhesive)


def load_file(path: str | Path) -> Adhesive:
    path = Path(path)

    try:
        return adhesive_from_dict(json.loads(path.read_text()))

    except Exception as exc:  # re-raise with the offending file named
        raise ValueError(f"{path}: {exc}") from exc


def save_file(adhesive: Adhesive, path: str | Path) -> None:
    Path(path).write_text(dumps(adhesive_to_dict(adhesive)))


def load_all(data_dir: str | Path = DATA_DIR) -> list[Adhesive]:
    """
    Load every ``*.json`` adhesive below ``data_dir``
    """

    return [load_file(p) for p in sorted(Path(data_dir).rglob("*.json"))]
