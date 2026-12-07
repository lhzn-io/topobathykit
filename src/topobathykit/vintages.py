"""Vintage sets: the upstream data versions a product was built from.

Upstream data is written once and read many times. A source that restates historic data
(NOAA re-issuing a BlueTopo tile, a new VDatum release) gets a new vintage; the old one is
kept. A product records the vintages it used as a *vintage set*:

    {"noaa_bluetopo": {"BH4XC5FJ": "20261116-5dd5daf4", ...},
     "vdatum": {"release": "4.8", "geoid": "geoid18"}}

The set is stored once under ``<cache_root>/vintage_sets/<set_id>.json``, where ``set_id``
is the first 16 hex digits of the SHA-256 of its canonical JSON. A request can pass a
``set_id`` back to rebuild from exactly those vintages (a *pin*).
"""

import hashlib
import json
import logging
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .config import get_cache_root

logger = logging.getLogger(__name__)

VintageSet = dict[str, dict[str, str]]

SET_ID_LENGTH = 16


class VintagePinError(LookupError):
    """A pinned vintage set does not cover the request (a tile, release or source is missing)."""


class VintageUnavailableError(LookupError):
    """A pinned vintage is named in the set but its data is not available on this host."""


def vintage_sets_dir() -> Path:
    return get_cache_root() / "vintage_sets"


def canonical_json(vintages: Mapping[str, Mapping[str, str]]) -> str:
    """Canonical JSON for a vintage set: sorted keys, no whitespace, empty sources dropped."""
    cleaned = {src: dict(items) for src, items in vintages.items() if items}
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":"))


def set_id(vintages: Mapping[str, Mapping[str, str]]) -> str:
    """Content address of a vintage set; empty string for an empty set."""
    text = canonical_json(vintages)
    if text == "{}":
        return ""
    return hashlib.sha256(text.encode()).hexdigest()[:SET_ID_LENGTH]


def merge(sets: Iterable[Mapping[str, Mapping[str, str]] | None]) -> VintageSet:
    """Union of vintage sets.

    Two sets naming different vintages of one item (possible only when a source refreshed
    during a multi-cell request) keep the later one; the conflict is logged.
    """
    merged: VintageSet = {}
    for vs in sets:
        if not vs:
            continue
        for src, items in vs.items():
            target = merged.setdefault(src, {})
            for item, vintage in items.items():
                previous = target.get(item)
                if previous is not None and previous != vintage:
                    logger.warning(f"Vintage conflict for {src}/{item}: {previous} and {vintage}")
                target[item] = str(vintage)
    return {src: items for src, items in merged.items() if items}


def save(vintages: Mapping[str, Mapping[str, str]]) -> str:
    """Write a vintage set (once) and return its ID; an empty set is not written."""
    sid = set_id(vintages)
    if not sid:
        return sid
    path = vintage_sets_dir() / f"{sid}.json"
    if path.exists():
        return sid
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(json.loads(canonical_json(vintages)), indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return sid


def load(sid: str) -> VintageSet:
    """Read a stored vintage set; KeyError if no set has this ID."""
    if not sid or not all(c in "0123456789abcdef" for c in sid):
        raise KeyError(f"Not a vintage set ID: {sid!r}")
    path = vintage_sets_dir() / f"{sid}.json"
    if not path.exists():
        raise KeyError(f"Unknown vintage set: {sid}")
    data = json.loads(path.read_text())
    return {str(src): {str(k): str(v) for k, v in items.items()} for src, items in data.items()}


def is_archive_path(path: Path, cache_root: Path | None = None) -> bool:
    """True for archived upstream data, which cache purges and clears must keep.

    Archived: the BlueTopo tile schemes and tile vintages, BlueTopo Zarrs whose raw GeoTIFF
    is not archived (the only copy of that vintage, for example a legacy label), the VDatum
    offsets database, and stored vintage sets.
    """
    root = cache_root or get_cache_root()
    try:
        parts = Path(path).resolve().relative_to(Path(root).resolve()).parts
    except ValueError:
        return False
    if not parts:
        return False
    if parts[0] == "vintage_sets" or parts[0].startswith("vdatum.sqlite"):
        return True
    if parts[0] == "noaa_bluetopo" and len(parts) > 1:
        if parts[1] in ("schemes", "archive", "BlueTopo_Tile_Scheme.gpkg"):
            return True
        if parts[1] == "zarr" and len(parts) > 2 and "@" in parts[2]:
            tile, rest = parts[2].split("@", 1)
            vintage = rest.split("_navd88", 1)[0]
            vintage_dir = Path(root) / "noaa_bluetopo" / "archive" / tile / vintage
            archived = any(vintage_dir.glob("*.tif")) or any(vintage_dir.glob("*.tiff"))
            return not archived
    return False


def from_attrs(attrs: Mapping[str, Any]) -> VintageSet:
    """The vintage set stored in dataset attributes (``source_vintages`` or its JSON form)."""
    raw = attrs.get("source_vintages")
    if raw is None and "source_vintages_json" in attrs:
        try:
            raw = json.loads(attrs["source_vintages_json"])
        except (TypeError, ValueError) as e:
            logger.warning(f"Could not parse source_vintages_json: {e}")
            raw = None
    if not isinstance(raw, Mapping):
        return {}
    return merge([raw])
