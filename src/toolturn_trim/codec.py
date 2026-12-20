"""Compact UTF-8 output with exact decimals for file-based inputs."""

import json
from decimal import Decimal, InvalidOperation

from .types import HistoryError


def _unique(items):
    fields = dict(items)
    if len(fields) != len(items):
        raise HistoryError("duplicate_json_key")
    return fields


def _reject(_):
    raise HistoryError("invalid_number")


def decode(raw: bytes):
    try:
        return json.loads(
            raw.decode("utf-8-sig"),
            object_pairs_hook=_unique,
            parse_float=Decimal,
            parse_constant=_reject,
        )
    except HistoryError:
        raise
    except (ValueError, RecursionError, InvalidOperation):
        raise HistoryError("invalid_json") from None


def _text(value):
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise HistoryError("non_string_key")
        return "{" + ",".join(_text(k) + ":" + _text(v) for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ",".join(_text(v) for v in value) + "]"
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise HistoryError("invalid_number")
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    raise HistoryError("non_json_value")


def encode(value) -> bytes:
    """Encode exactly what the CLI writes, without a trailing newline."""
    try:
        return _text(value).encode("utf-8")
    except HistoryError:
        raise
    except (ValueError, RecursionError):
        raise HistoryError("invalid_json") from None
