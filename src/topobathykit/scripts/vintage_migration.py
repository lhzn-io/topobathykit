"""Label a cache built before vintage tracking with the upstream vintages it holds.

Run through ``cache_manager --migrate-vintages`` (preview) and ``--apply``. Steps, in order:

1. VDatum: copy the pre-release offsets into the release table under the release the
   operator names (``--vdatum-release``, default 4.8).
2. BAG Zarrs: record that release, and where the offset can be recovered from the cache,
   the offset type, value and point, so a later release is applied as a correction. NOAA
   topobathy Zarrs shifted from the ellipsoid already record their offset and get all
   three.
3. BlueTopo Zarrs: rename ``<tile>_navd88_v2.zarr`` to ``<tile>@<vintage>_navd88_v3.zarr``.
   The vintage comes from the GeoTIFF URL the tile was fetched from (``tile_url_cache.json``)
   matched against every local tile scheme; unmatched tiles get ``legacy-<YYYYMMDD>`` (the
   GeoTIFF date when known, else the Zarr's build date). These Zarrs are the only copy of
   their vintage and cache purges keep them.
4. Fused cells: move each cell to the key that names the vintages it was built from and
   record its vintage set. A cell whose vintages are still the latest becomes a cache hit
   again; one built from a superseded BlueTopo tile is kept for pinned requests only.

Run it with the service stopped: until step 3 the service sees no BlueTopo Zarr under the
new names and would rebuild every tile.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import xarray as xr
import zarr

from topobathykit import vdatum, vintages
from topobathykit.config import get_cache_root
from topobathykit.providers.bluetopo_archive import LEGACY_PREFIX, TileIssue, read_scheme

logger = logging.getLogger(__name__)

LEGACY_BLUETOPO_SUFFIX = "_navd88_v2.zarr"
_TIFF_DATE_RE = re.compile(r"_(\d{8})\.tiff?$", re.IGNORECASE)
CANDIDATE_TYPES = ("mllw_navd88", "ellipsoid_navd88")


def _say(msg: str) -> None:
    print(msg, flush=True)


def update_zarr_attrs(path: Path, updates: dict[str, Any], variables: list[str] | None = None) -> None:
    """Merge `updates` into a Zarr's group attributes, or into the named arrays' attributes,
    and refresh consolidated metadata when the store has it."""
    group = zarr.open_group(str(path), mode="r+")
    if variables:
        for name in variables:
            group[name].attrs.update(updates)
    else:
        group.attrs.update(updates)
    consolidated = (path / ".zmetadata").exists()
    zarr_json = path / "zarr.json"
    if not consolidated and zarr_json.exists():
        consolidated = json.loads(zarr_json.read_text()).get("consolidated_metadata") is not None
    if consolidated:
        zarr.consolidate_metadata(str(path))


# ---------------------------------------------------------------------------
# 1-2. VDatum
# ---------------------------------------------------------------------------


def _recover_offset(ds: xr.Dataset, release: str) -> dict[str, Any] | None:
    """The offset attributes a BAG Zarr was built with, from cached offsets at `release`.

    Mirrors the build: candidate points in the same order, the robust search reading only
    the cache. Returns None when no candidate, or more than one offset type, matches.
    """
    from pyproj import Transformer

    if ds.rio.crs is None:
        return None
    minx, miny, maxx, maxy = ds.rio.bounds()
    candidates = [
        ((minx + maxx) / 2, (miny + maxy) / 2),
        (minx, miny),
        (maxx, maxy),
        (minx, maxy),
        (maxx, miny),
    ]
    transformer = Transformer.from_crs(ds.rio.crs, "EPSG:4326", always_xy=True)
    for cx, cy in candidates:
        lon, lat = transformer.transform(cx, cy)
        hits: dict[str, float] = {}
        for offset_type in CANDIDATE_TYPES:
            try:
                hits[offset_type] = vdatum.get_robust_offset(
                    offset_type, lat, lon, release=release, cache_only=True
                )
            except (vdatum.VDatumNoDataError, vdatum.VDatumReleaseUnavailableError):
                continue
        if len(hits) == 1:
            ((offset_type, offset),) = hits.items()
            return vdatum.applied_offset_attrs(offset_type, offset, lat, lon, release)
        if len(hits) > 1:
            return None
    return None


def label_vdatum(release: str, dry_run: bool = True, cache_root: Path | None = None) -> dict[str, int]:
    """Steps 1-2: copy legacy offsets under `release` and label BAG Zarrs with it."""
    root = cache_root or get_cache_root()
    counts = {"offsets": 0, "bag_full": 0, "bag_release_only": 0, "bag_skipped": 0}
    if dry_run:
        _say(f"[vdatum] would copy legacy offsets under release {release}")
    else:
        counts["offsets"] = vdatum.copy_legacy_offsets(release)
        _say(f"[vdatum] copied {counts['offsets']} legacy offsets under release {release}")

    for path in sorted((root / "ncei_bag" / "zarr").glob("*.zarr")):
        try:
            with xr.open_zarr(path, decode_coords="all") as ds:
                names = [str(n) for n in ds.data_vars]
                attrs = dict(ds[names[0]].attrs) if names else {}
                if attrs.get("vdatum_release"):
                    counts["bag_skipped"] += 1
                    continue
                # Offsets are read from the copied table, which a preview has not written.
                recovered = None if dry_run else _recover_offset(ds, release)
        except Exception as e:
            _say(f"[vdatum] {path.name}: unreadable, left unlabeled ({e})")
            counts["bag_skipped"] += 1
            continue
        if recovered is not None:
            updates = recovered
            counts["bag_full"] += 1
        else:
            # The release alone: honest for the record, but no read-time correction.
            updates = {"vdatum_release": release, "vdatum_geoid": vdatum.GEOID}
            counts["bag_release_only"] += 1
        updates["vdatum_labeled_by"] = "migration"
        if not dry_run:
            update_zarr_attrs(path, updates, names)
    action = "would label" if dry_run else "labeled"
    _say(
        f"[vdatum] {action} BAG Zarrs: {counts['bag_full']} with offset and point, "
        f"{counts['bag_release_only']} with release only; {counts['bag_skipped']} skipped"
    )
    counts.update(label_topobathy(release, dry_run=dry_run, cache_root=root))
    return counts


def label_topobathy(release: str, dry_run: bool = True, cache_root: Path | None = None) -> dict[str, int]:
    """Step 2, NOAA topobathy: tiles shifted from the ellipsoid already record the offset.

    The offset (``vdatum_offset``), its type (ellipsoid to NAVD88) and its point (the tile
    center) are all known, so the full release attributes are written without a lookup.
    """
    from pyproj import Transformer

    root = cache_root or get_cache_root()
    counts = {"topobathy_labeled": 0, "topobathy_skipped": 0}
    for path in sorted((root / "noaa_topobathy" / "zarr").glob("*.zarr")):
        try:
            with xr.open_zarr(path, decode_coords="all") as ds:
                names = [str(n) for n in ds.data_vars]
                if not names:
                    continue
                attrs = dict(ds[names[0]].attrs)
                if "vdatum_offset" not in attrs or attrs.get("vdatum_release"):
                    continue
                crs = ds[names[0]].rio.crs or ds.rio.crs
                minx, miny, maxx, maxy = ds[names[0]].rio.bounds()
        except Exception as e:
            _say(f"[vdatum] {path.name}: unreadable, left unlabeled ({e})")
            counts["topobathy_skipped"] += 1
            continue
        if crs is None:
            counts["topobathy_skipped"] += 1
            continue
        lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(
            (minx + maxx) / 2, (miny + maxy) / 2
        )
        offset = float(attrs["vdatum_offset"])
        updates = vdatum.applied_offset_attrs("ellipsoid_navd88", offset, lat, lon, release)
        updates["vdatum_labeled_by"] = "migration"
        counts["topobathy_labeled"] += 1
        if not dry_run:
            update_zarr_attrs(path, updates, names)
    action = "would label" if dry_run else "labeled"
    _say(
        f"[vdatum] {action} {counts['topobathy_labeled']} ellipsoid-shifted topobathy Zarrs; "
        f"{counts['topobathy_skipped']} skipped"
    )
    return counts


# ---------------------------------------------------------------------------
# 3. BlueTopo
# ---------------------------------------------------------------------------


def _scheme_issues(bt_root: Path) -> dict[str, dict[str, TileIssue]]:
    """Every issue of every tile in every local scheme, by tile and GeoTIFF file name."""
    paths = sorted((bt_root / "schemes").glob("*.gpkg"))
    legacy = bt_root / "BlueTopo_Tile_Scheme.gpkg"
    if legacy.exists():
        paths.append(legacy)
    found: dict[str, dict[str, TileIssue]] = {}
    for path in paths:
        try:
            issues = read_scheme(path)
        except Exception as e:
            _say(f"[bluetopo] cannot read scheme {path.name}: {e}")
            continue
        for tile, issue in issues.items():
            found.setdefault(tile, {})[issue.geotiff_name] = issue
    return found


def _bluetopo_vintage(
    tile: str, url: str | None, issues: dict[str, dict[str, TileIssue]], zarr_path: Path
) -> tuple[str, str]:
    """(vintage, evidence) for a pre-archive BlueTopo Zarr."""
    if url:
        name = url.rsplit("/", 1)[-1]
        issue = issues.get(tile, {}).get(name)
        if issue is not None and issue.vintage is not None:
            return issue.vintage, f"scheme {issue.scheme}"
        match = _TIFF_DATE_RE.search(name)
        if match:
            return f"{LEGACY_PREFIX}{match.group(1)}", f"URL {name}, not in any local scheme"
    built = datetime.fromtimestamp(zarr_path.stat().st_mtime, UTC).strftime("%Y%m%d")
    return f"{LEGACY_PREFIX}{built}", "no URL; Zarr build date"


def label_bluetopo(dry_run: bool = True, cache_root: Path | None = None) -> dict[str, str]:
    """Step 3: rename pre-archive BlueTopo Zarrs by tile vintage; returns tile -> vintage."""
    root = cache_root or get_cache_root()
    bt_root = root / "noaa_bluetopo"
    url_cache: dict[str, str] = {}
    url_cache_path = bt_root / "tile_url_cache.json"
    if url_cache_path.exists():
        try:
            url_cache = {str(k): str(v) for k, v in json.loads(url_cache_path.read_text()).items()}
        except (OSError, ValueError) as e:
            _say(f"[bluetopo] cannot read {url_cache_path.name}: {e}")
    issues = _scheme_issues(bt_root)

    labels: dict[str, str] = {}
    matched = legacy = 0
    for path in sorted((bt_root / "zarr").glob(f"*{LEGACY_BLUETOPO_SUFFIX}")):
        tile = path.name.removesuffix(LEGACY_BLUETOPO_SUFFIX)
        vintage, evidence = _bluetopo_vintage(tile, url_cache.get(tile), issues, path)
        labels[tile] = vintage
        if vintage.startswith(LEGACY_PREFIX):
            legacy += 1
        else:
            matched += 1
        dest = path.with_name(f"{tile}@{vintage}_navd88_v3.zarr")
        logger.debug(f"{tile}: {vintage} ({evidence})")
        if dry_run:
            continue
        if dest.exists():
            _say(f"[bluetopo] {dest.name} exists; {path.name} left in place")
            continue
        os.replace(path, dest)
        update_zarr_attrs(
            dest, {"bluetopo_tile": tile, "bluetopo_vintage": vintage, "bluetopo_label": evidence}
        )
    for path in sorted((bt_root / "zarr").glob("*@*_navd88_v3.zarr")):
        tile, rest = path.name.split("@", 1)
        labels.setdefault(tile, rest.removesuffix("_navd88_v3.zarr"))
    action = "would rename" if dry_run else "renamed"
    _say(
        f"[bluetopo] {action} {matched + legacy} Zarrs: "
        f"{matched} matched to a scheme row, {legacy} legacy labels"
    )
    return labels


# ---------------------------------------------------------------------------
# 4. Fused cells
# ---------------------------------------------------------------------------


def rekey_fused(
    pin: vintages.VintageSet, dry_run: bool = True, cache_root: Path | None = None
) -> dict[str, int]:
    """Step 4: move each fused cell to the key of the vintages it was built from.

    `pin` names every vintage the cache holds (the labels of steps 1-3). For each cell the
    providers name the subset its halo covers, as they would for a pinned request.
    """
    from topobathykit.policy.loader import load_policy
    from topobathykit.runtime import PIN_ERRORS, get_fused_cache_info, key_vintages

    root = cache_root or get_cache_root()
    policies = {p.stem.rsplit(".", 1)[-1]: p for p in (root / "policies").glob("*.yaml")}
    counts = {"moved": 0, "unchanged": 0, "skipped": 0}
    fused_root = root / "fused_zarr"
    policy_dirs = sorted(p for p in fused_root.iterdir() if p.is_dir()) if fused_root.exists() else []
    for policy_dir in policy_dirs:
        policy_path = policies.get(policy_dir.name)
        if policy_path is None:
            counts["skipped"] += sum(1 for _ in policy_dir.glob("*.zarr"))
            continue
        for cell in sorted(policy_dir.glob("*.zarr")):
            try:
                with xr.open_zarr(cell) as ds:
                    attrs = dict(ds.attrs)
                if attrs.get("vintage_set") or "cell_bbox" not in attrs or "resolution_m" not in attrs:
                    counts["skipped"] += 1
                    continue
                west, south, east, north = (float(v) for v in attrs["cell_bbox"])
                bbox = (west, south, east, north)
                new_path, _ = get_fused_cache_info(
                    str(policy_path), bbox, resolution=float(attrs["resolution_m"]), pin=pin
                )
            except PIN_ERRORS as e:
                logger.debug(f"{cell.name}: not covered by the cache's vintages ({e})")
                counts["skipped"] += 1
                continue
            except Exception as e:
                _say(f"[fused] {cell.name}: {e}")
                counts["skipped"] += 1
                continue
            if new_path.parent != cell.parent:
                # Built by another fusion algorithm or policy version: never read again.
                counts["skipped"] += 1
                continue
            if new_path == cell:
                counts["unchanged"] += 1
                continue
            counts["moved"] += 1
            if dry_run or new_path.exists():
                continue
            vs = key_vintages(load_policy(str(policy_path)), bbox, pin)
            os.replace(cell, new_path)
            update_zarr_attrs(
                new_path,
                {
                    "cache_key": new_path.stem,
                    "source_vintages_json": vintages.canonical_json(vs),
                    "vintage_set": vintages.save(vs),
                },
            )
    action = "would move" if dry_run else "moved"
    _say(
        f"[fused] {action} {counts['moved']} cells; {counts['unchanged']} unchanged, "
        f"{counts['skipped']} skipped (older algorithm, no cell attributes, or not covered)"
    )
    return counts


def migrate(vdatum_release: str = "4.8", dry_run: bool = True) -> None:
    """Steps 1-4; previews unless `dry_run` is False."""
    os.environ.setdefault("TOPOBATHY_BLUETOPO_SCHEME_REFRESH", "0")
    _say(f"Vintage migration ({'preview' if dry_run else 'apply'}), cache {get_cache_root()}")
    label_vdatum(vdatum_release, dry_run=dry_run)
    labels = label_bluetopo(dry_run=dry_run)
    pin: vintages.VintageSet = {"vdatum": {"release": vdatum_release, "geoid": vdatum.GEOID}}
    if labels:
        pin["noaa_bluetopo"] = labels
    if dry_run:
        _say("[fused] preview skipped: cell keys depend on the labels written by --apply")
        return
    vdatum.clear_memo()
    rekey_fused(pin, dry_run=False)
