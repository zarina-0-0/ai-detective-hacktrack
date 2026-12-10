"""Ternary p-adic classification and ultrametric distance for evidence claims."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any

P = 3

SOURCE_LEVELS = {
    0: "системный/документальный",
    1: "свидетельство",
    2: "правило/интерпретация",
}
STATUS_LEVELS = {
    0: "установленный факт",
    1: "сообщение/предположение",
    2: "спорное/исключение",
}
TIME_LEVELS = {
    0: "до события",
    1: "во время события",
    2: "после/неизвестно",
}

# Incident window used for temporal bucketing in this synthetic case:
# 18 Oct 2026, from the first relevant operation (16:05) through restoration (18:00).
TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)")


def source_level(document: dict[str, Any]) -> int:
    kind = str(document.get("source_type", "")).lower()
    if kind in {"statement", "witness", "interview", "testimony"}:
        return 1
    if kind in {"policy", "rule", "interpretation"}:
        return 2
    return 0


def status_level(claim: dict[str, Any]) -> int:
    status = str(claim.get("status", "")).lower()
    if status == "direct":
        return 0
    if status in {"reported", "inferred"}:
        return 1
    if status == "disputed":
        return 2
    raise ValueError(f"Unknown claim status: {status!r}")


def time_level(claim: dict[str, Any], document: dict[str, Any]) -> int:
    """
    Infer the temporal bucket from explicit HH:MM timestamps in claim/evidence.
    If there is no event timestamp, use document creation time: policy predates
    the incident; post-event reports and undated material are bucket 2.
    """
    text = f"{claim.get('text', '')} {claim.get('evidence', '')}"
    times = TIME_RE.findall(text)
    if times:
        # Use the first explicit time in the evidence text.
        hour, minute, second = map(lambda x: int(x or 0), times[0])
        value = hour * 3600 + minute * 60 + second
        start = 16 * 3600 + 5 * 60
        end = 18 * 3600
        if value < start:
            return 0
        if value <= end:
            return 1
        return 2

    created = str(document.get("created_at", ""))
    if created.startswith("17.10.2026"):
        return 0
    return 2


def encode_path(path: tuple[int, int, int] | list[int]) -> int:
    if len(path) != 3 or any(not isinstance(v, int) or v not in (0, 1, 2) for v in path):
        raise ValueError("p-adic path must contain exactly three digits in {0,1,2}")
    a0, a1, a2 = path
    return a0 + a1 * P + a2 * (P ** 2)


def decode_code(code: int) -> tuple[int, int, int]:
    if not isinstance(code, int) or code < 0 or code >= P ** 3:
        raise ValueError("code must be an integer in [0, 26]")
    a0 = code % P
    a1 = (code // P) % P
    a2 = (code // (P ** 2)) % P
    return a0, a1, a2


def annotate_claim(claim: dict[str, Any], document: dict[str, Any]) -> dict[str, Any]:
    path = (
        source_level(document),
        status_level(claim),
        time_level(claim, document),
    )
    return {
        **claim,
        "padic_path": list(path),
        "padic_code": encode_path(path),
        "padic_labels": [
            SOURCE_LEVELS[path[0]],
            STATUS_LEVELS[path[1]],
            TIME_LEVELS[path[2]],
        ],
    }


def common_prefix_length(x: tuple[int, ...] | list[int], y: tuple[int, ...] | list[int]) -> int:
    if len(x) != 3 or len(y) != 3:
        raise ValueError("paths must have length 3")
    for i, (a, b) in enumerate(zip(x, y)):
        if a != b:
            return i
    return 3


def padic_distance(x: tuple[int, ...] | list[int], y: tuple[int, ...] | list[int]) -> float:
    """d_3 = 3^-k; identical paths have distance zero by task convention."""
    k = common_prefix_length(x, y)
    return 0.0 if k == 3 else P ** (-k)


def group_by_padic(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Group claims by the full ternary branch (a0,a1,a2).
    Within each branch, order by event time where available, then claim_id.
    The records are not added or removed: this is a presentation-only transform.
    """
    groups: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    for claim in claims:
        path = tuple(claim["padic_path"])
        groups.setdefault(path, []).append(claim)

    result = []
    for path in sorted(groups):
        items = sorted(
            groups[path],
            key=lambda c: (
                _time_sort_key(c.get("text", "") + " " + c.get("evidence", "")),
                c["claim_id"],
            ),
        )
        result.append({
            "path": list(path),
            "code": encode_path(path),
            "labels": [
                SOURCE_LEVELS[path[0]],
                STATUS_LEVELS[path[1]],
                TIME_LEVELS[path[2]],
            ],
            "claims": items,
        })
    return result


def _time_sort_key(text: str) -> int:
    match = TIME_RE.search(text)
    if not match:
        return 24 * 3600
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + int(s or 0)
