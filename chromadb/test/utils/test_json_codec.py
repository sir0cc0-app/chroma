from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import httpx
import numpy as np
import pytest
import tomllib
from packaging.requirements import Requirement

from chromadb.api.async_fastapi import AsyncFastAPI
from chromadb.api.fastapi import FastAPI
from chromadb.utils.json import dumps, loads

ROOT = Path(__file__).parents[3]


def test_client_runtime_does_not_depend_on_orjson() -> None:
    projects = [
        tomllib.loads((ROOT / "pyproject.toml").read_text()),
        tomllib.loads((ROOT / "clients" / "python" / "pyproject.toml").read_text()),
    ]

    assert projects[0]["project"]["name"] == "chromadb-client"
    assert projects[0]["project"]["version"] == "1.5.9"
    for project in projects:
        assert not any(
            Requirement(dependency).name == "orjson"
            for dependency in project["project"]["dependencies"]
        )

    for requirements_path in [
        ROOT / "requirements.txt",
        ROOT / "clients" / "python" / "requirements.txt",
    ]:
        requirements = [
            Requirement(line)
            for raw_line in requirements_path.read_text().splitlines()
            if (line := raw_line.strip()) and not line.startswith("#")
        ]
        assert not any(requirement.name == "orjson" for requirement in requirements)


def test_python_source_does_not_import_orjson() -> None:
    imports: list[str] = []
    for path in (ROOT / "chromadb").rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(
                    alias.name.partition(".")[0]
                    for alias in node.names
                    if alias.name.partition(".")[0] == "orjson"
                )
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.partition(".")[0] == "orjson"
            ):
                imports.append(node.module.partition(".")[0])

    assert imports == []


def test_json_codec_preserves_numpy_and_native_special_values() -> None:
    payload = {
        "array": np.array([[1.0, math.nan], [math.inf, -math.inf]]),
        "integer": np.int64(7),
        "boolean": np.bool_(True),
        "uuid": UUID("12345678-1234-5678-1234-567812345678"),
        "created_at": datetime(2026, 12, 11, 22, 30, tzinfo=timezone.utc),
    }

    encoded = dumps(payload)

    assert isinstance(encoded, bytes)
    assert loads(encoded) == {
        "array": [[1.0, None], [None, None]],
        "integer": 7,
        "boolean": True,
        "uuid": "12345678-1234-5678-1234-567812345678",
        "created_at": "2026-12-11T22:30:00+00:00",
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.float16(0.1), b"0.099975586"),
        (np.float32(0.1), b"0.1"),
        (np.array([np.float16(0.1)]), b"[0.099975586]"),
        (np.array([np.float32(0.1)]), b"[0.1]"),
    ],
)
def test_json_codec_preserves_orjson_numpy_float_spelling(
    value: object, expected: bytes
) -> None:
    assert dumps(value) == expected


def test_json_codec_recursively_normalizes_dataclasses_and_enums() -> None:
    @dataclass
    class Payload:
        values: np.ndarray
        non_finite: float

    class NonFinite(Enum):
        VALUE = math.inf

    assert loads(
        dumps(
            {
                "payload": Payload(np.array([1.0, math.nan]), -math.inf),
                "enum": NonFinite.VALUE,
            }
        )
    ) == {
        "payload": {"values": [1.0, None], "non_finite": None},
        "enum": None,
    }


def test_json_codec_rejects_non_string_keys_nested_in_dataclasses() -> None:
    @dataclass
    class Payload:
        value: dict[object, str]

    with pytest.raises(TypeError, match="JSON object keys must be strings"):
        dumps(Payload({1: "unsafe"}))


def test_json_codec_rejects_non_finite_input_tokens() -> None:
    with pytest.raises(ValueError):
        loads(b'{"value":NaN}')


@pytest.mark.parametrize("payload", [b"1e400", b"-1e400"])
def test_json_codec_rejects_exponent_overflow(payload: bytes) -> None:
    with pytest.raises(ValueError):
        loads(payload)


@pytest.mark.parametrize(
    ("payload", "expected", "expected_type"),
    [
        (b"18446744073709551615", 18446744073709551615, int),
        (b"18446744073709551616", 1.8446744073709552e19, float),
        (b"-9223372036854775808", -9223372036854775808, int),
        (b"-9223372036854775809", -9.223372036854776e18, float),
    ],
)
def test_json_codec_preserves_orjson_integer_range_behavior(
    payload: bytes, expected: int | float, expected_type: type[object]
) -> None:
    parsed = loads(payload)

    assert parsed == expected
    assert type(parsed) is expected_type


@pytest.mark.parametrize(
    "payload",
    [
        b'"\\ud800"',
        b'"\\udc00"',
        b'\xef\xbb\xbf{"value":1}',
        '{"value":1}'.encode("utf-16"),
    ],
)
def test_json_codec_rejects_input_encodings_rejected_by_orjson(payload: bytes) -> None:
    with pytest.raises((UnicodeDecodeError, ValueError)):
        loads(payload)


def test_sync_client_serializes_numpy_request_and_parses_response() -> None:
    api = object.__new__(FastAPI)
    api._api_url = "https://chroma.example"
    api._session = MagicMock()
    api._session.request.return_value = httpx.Response(
        200, json={"ok": True}, request=httpx.Request("POST", "https://chroma.example")
    )

    result = api._make_request("post", "/collections", json={"v": np.int64(7)})

    assert result == {"ok": True}
    assert api._session.request.call_args.kwargs["content"] == b'{"v":7}'


@pytest.mark.anyio
async def test_async_client_serializes_numpy_request_and_parses_response() -> None:
    api = object.__new__(AsyncFastAPI)
    api._api_url = "https://chroma.example"
    client = MagicMock()
    client.request = AsyncMock(
        return_value=httpx.Response(
            200,
            json={"ok": True},
            request=httpx.Request("POST", "https://chroma.example"),
        )
    )
    api._get_client = MagicMock(return_value=client)

    result = await api._make_request(
        "post", "/collections", json={"v": np.float32(1.5)}
    )

    assert result == {"ok": True}
    assert client.request.await_args.kwargs["content"] == b'{"v":1.5}'
