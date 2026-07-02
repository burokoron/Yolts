"""JSON payload parsing helpers shared across tamanobori packages.

Callers are expected to pre-validate top-level key presence with a schema check
(for example ``_validate_object_keys``); these helpers assume ``payload[field_name]``
exists and only enforce type and value contracts.

Optional field helpers accept ``null``; other invalid types reuse the required
helper error message without an ``or null`` suffix, consistent with
``_require_optional_int`` and ``_require_optional_float``.
"""

from __future__ import annotations

from collections.abc import Mapping


def _validate_object_keys(
    payload: Mapping[str, object],
    *,
    expected_field_names: frozenset[str] | set[str],
) -> None:
    missing_keys = sorted(expected_field_names - payload.keys())
    if missing_keys:
        msg = f"missing keys: {missing_keys}"
        raise ValueError(msg)

    unknown_keys = sorted(set(payload.keys()) - expected_field_names)
    if unknown_keys:
        msg = f"unknown keys: {unknown_keys}"
        raise ValueError(msg)


def _require_str(payload: Mapping[str, object], field_name: str) -> str:
    return _require_str_value(payload[field_name], field_name=field_name)


def _require_optional_str(payload: Mapping[str, object], field_name: str) -> str | None:
    value = payload[field_name]
    if value is None:
        return None
    return _require_str_value(value, field_name=field_name)


def _require_int(payload: Mapping[str, object], field_name: str) -> int:
    return _require_int_value(payload[field_name], field_name=field_name)


def _require_non_negative_int(payload: Mapping[str, object], field_name: str) -> int:
    value = _require_int(payload, field_name)
    if value < 0:
        msg = f"{field_name} must be non-negative; got {value}"
        raise ValueError(msg)
    return value


def _require_optional_int(payload: Mapping[str, object], field_name: str) -> int | None:
    value = payload[field_name]
    if value is None:
        return None
    return _require_int_value(value, field_name=field_name)


def _require_float(payload: Mapping[str, object], field_name: str) -> float:
    return _require_float_value(payload[field_name], field_name=field_name)


def _require_optional_float(
    payload: Mapping[str, object],
    field_name: str,
) -> float | None:
    value = payload[field_name]
    if value is None:
        return None
    return _require_float_value(value, field_name=field_name)


def _require_int_tuple(
    payload: Mapping[str, object],
    field_name: str,
) -> tuple[int, ...]:
    return _parse_int_sequence(payload[field_name], field_name=field_name)


def _require_str_tuple(
    payload: Mapping[str, object],
    field_name: str,
) -> tuple[str, ...]:
    return _parse_str_sequence(payload[field_name], field_name=field_name)


def _require_str_value(value: object, *, field_name: str) -> str:
    if not isinstance(value, str):
        msg = f"{field_name} must be a string, got {type(value).__name__}"
        raise ValueError(msg)
    return value


def _require_int_value(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{field_name} must be an integer, got {type(value).__name__}"
        raise ValueError(msg)
    return value


def _require_float_value(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"{field_name} must be a number, got {type(value).__name__}"
        raise ValueError(msg)
    return float(value)


def _parse_int_sequence(value: object, *, field_name: str) -> tuple[int, ...]:
    if not isinstance(value, list):
        msg = f"{field_name} must be an array, got {type(value).__name__}"
        raise ValueError(msg)
    return tuple(
        _require_int_value(item, field_name=f"{field_name}[{index}]")
        for index, item in enumerate(value)
    )


def _parse_float_sequence(value: object, *, field_name: str) -> tuple[float, ...]:
    if not isinstance(value, list):
        msg = f"{field_name} must be an array, got {type(value).__name__}"
        raise ValueError(msg)
    return tuple(
        _require_float_value(item, field_name=f"{field_name}[{index}]")
        for index, item in enumerate(value)
    )


def _parse_str_sequence(value: object, *, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        msg = f"{field_name} must be an array, got {type(value).__name__}"
        raise ValueError(msg)
    return tuple(
        _require_str_value(item, field_name=f"{field_name}[{index}]")
        for index, item in enumerate(value)
    )
