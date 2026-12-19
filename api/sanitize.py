"""Sanitization helpers: finite JSON enforcement and safe error redaction."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'<>]+")
_POSIX_ROOT_RE = re.compile(r"/(?:home|Users|var|etc|opt)/[^\s\"'<>]+")


def sanitize_error_message(msg: str) -> str:
    """Strip local filesystem paths from error strings returned over HTTP."""
    cleaned = _WIN_PATH_RE.sub("<local-path>", str(msg))
    cleaned = _POSIX_ROOT_RE.sub("<local-path>", cleaned)
    return cleaned


def ensure_finite_json(obj: Any) -> Any:
    """Recursively normalize numpy scalars and convert NaN/Infinity to explicit None."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, np.ndarray):
        return [ensure_finite_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): ensure_finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [ensure_finite_json(x) for x in obj]
    return obj
