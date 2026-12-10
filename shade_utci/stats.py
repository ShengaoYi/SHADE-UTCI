"""Normalization statistics.

The JSON file holds {"inputs": {name: {"mean", "std", ...}}, "targets": {name: {...}},
"training_manifest_hash": str}. Statistics are estimated from the training split only
and are shared by every model of the benchmark (see README).
"""

from __future__ import annotations

import json


def load_stats(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
