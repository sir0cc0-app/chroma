from __future__ import annotations

import dataclasses
import json
import math
from datetime import date, datetime, time
from enum import Enum
from typing import Any
from uuid import UUID

import numpy as np


def _normalize(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _normalize(value[()])
        return [_normalize(item) for item in value]
    if isinstance(value, np.floating):
        if not np.isfinite(value):
            return None
        if value.dtype.itemsize < np.dtype(np.float32).itemsize:
            value = np.float32(value)
        return float(str(value))
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.generic):
        return _normalize(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _normalize(
            {
                field.name: getattr(value, field.name)
                for field in dataclasses.fields(value)
            }
        )
    if isinstance(value, Enum):
        return _normalize(value.value)
    if isinstance(value, (date, datetime, time, UUID)):
        return str(value) if isinstance(value, UUID) else value.isoformat()
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("JSON object keys must be strings")
        return {key: _normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    return value


def dumps(value: Any) -> bytes:
    """Serialize JSON as UTF-8 bytes, including NumPy payloads."""
    return json.dumps(
        _normalize(value),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("JSON number is outside the finite double range")
    return parsed


def _parse_orjson_integer(value: str) -> int | float:
    parsed = int(value)
    if -(2**63) <= parsed <= 2**64 - 1:
        return parsed
    return _parse_finite_float(value)


def _reject_unpaired_surrogates(value: Any) -> None:
    if isinstance(value, str):
        if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
            raise ValueError("Invalid unpaired Unicode surrogate in JSON string")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_unpaired_surrogates(key)
            _reject_unpaired_surrogates(item)
        return
    if isinstance(value, list):
        for item in value:
            _reject_unpaired_surrogates(item)


def loads(value: str | bytes | bytearray) -> Any:
    """Parse strict UTF-8 JSON with orjson-compatible input rejection."""
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8")

    parsed = json.loads(
        value,
        parse_constant=_reject_constant,
        parse_float=_parse_finite_float,
        parse_int=_parse_orjson_integer,
    )
    _reject_unpaired_surrogates(parsed)
    return parsed
