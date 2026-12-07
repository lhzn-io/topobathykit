"""BlueTopo tile vintages: every tile scheme and every issued GeoTIFF is kept.

NOAA's bucket holds only the current tile scheme and one GeoTIFF per tile; a re-issue
deletes the old file. This module keeps the history locally:

    <cache_root>/noaa_bluetopo/
      schemes/BlueTopo_Tile_Scheme_<YYYYMMDD_HHMMSS>.gpkg   every scheme seen
      archive/<tile>/<vintage>/
        BlueTopo_<tile>_<YYYYMMDD>.tiff                     raw upstream bytes, SHA-256 verified
        BlueTopo_<tile>_<YYYYMMDD>.tiff.aux.xml             RAT, SHA-256 verified
        vintage.json

A vintage ID is ``<YYYYMMDD from the GeoTIFF name>-<first 8 hex of its SHA-256>``, for
example ``20261116-5dd5daf4``. Vintages cached before archiving began, with no raw file,
are labeled ``legacy-<YYYYMMDD>`` by ``cache_manager.py label-bluetopo-vintages``.

``vintage.json`` is the shared record for archived upstream items (forcingkit uses the same
fields): source, item, vintage, delivered_date, scheme, upstream_url, sha256, rat_sha256,
bytes, fetched_at, and location (``local`` or a ``gs://`` URI once offloaded).
"""

import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests  # type: ignore
from filelock import FileLock

from ..vintages import VintageUnavailableError

logger = logging.getLogger(__name__)

SOURCE = "noaa_bluetopo"
BUCKET = "noaa-ocs-nationalbathymetry-pds"
BUCKET_HTTPS = f"https://{BUCKET}.s3.amazonaws.com/"
SCHEME_PREFIX = "BlueTopo/_BlueTopo_Tile_Scheme/"
LEGACY_PREFIX = "legacy-"
RECORD_NAME = "vintage.json"
DOWNLOAD_TIMEOUT_S = (10.0, 120.0)
_DATE_RE = re.compile(r"_(\d{8})\.tiff?$", re.IGNORECASE)


def vintage_id(geotiff_link: str, sha256: str | None) -> str:
    """``<YYYYMMDD>-<sha256[:8]>`` for a scheme row's GeoTIFF."""
    match = _DATE_RE.search(geotiff_link)
    date = match.group(1) if match else "nodate"
    return f"{date}-{(sha256 or 'nosha')[:8].lower()}"


def is_legacy(vintage: str) -> bool:
    return vintage.startswith(LEGACY_PREFIX)


@dataclass(frozen=True)
class TileIssue:
    """One tile's row in one tile scheme: the GeoTIFF NOAA served at that time."""

    tile: str
    geotiff_link: str | None
    geotiff_sha256: str | None
    rat_link: str | None
    rat_sha256: str | None
    delivered_date: str | None
    scheme: str

    @property
    def vintage(self) -> str | None:
        return vintage_id(self.geotiff_link, self.geotiff_sha256) if self.geotiff_link else None

    @property
    def geotiff_name(self) -> str:
        return Path(self.geotiff_link or "").name


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_scheme(path: Path) -> dict[str, TileIssue]:
    """Tile rows of a tile scheme GeoPackage, read with sqlite (no geometry)."""
    uri = f"file:{path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        row = conn.execute(
            "SELECT table_name FROM gpkg_contents WHERE data_type='features' LIMIT 1"
        ).fetchone()
        if row is None:
            raise ValueError(f"{path} has no feature table")
        table = row[0]
        cols = {r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')}

        def col(name: str) -> str:
            return f'"{name}"' if name in cols else "NULL"

        query = (
            f"SELECT tile, {col('GeoTIFF_Link')}, {col('GeoTIFF_SHA256_Checksum')}, {col('RAT_Link')}, "
            f'{col("RAT_SHA256_Checksum")}, {col("Delivered_Date")} FROM "{table}"'
        )
        issues: dict[str, TileIssue] = {}
        for tile, link, sha, rat, rat_sha, delivered in conn.execute(query):
            if tile is None:
                continue
            issues[str(tile)] = TileIssue(
                tile=str(tile),
                geotiff_link=link or None,
                geotiff_sha256=(sha or None) and str(sha).lower(),
                rat_link=rat or None,
                rat_sha256=(rat_sha or None) and str(rat_sha).lower(),
                delivered_date=None if delivered is None else str(delivered),
                scheme=path.stem,
            )
    return issues


def scheme_table_name(path: Path) -> str:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        row = conn.execute(
            "SELECT table_name FROM gpkg_contents WHERE data_type='features' LIMIT 1"
        ).fetchone()
    if row is None:
        raise ValueError(f"{path} has no feature table")
    return str(row[0])


class BlueTopoArchive:
    """Tile schemes and tile vintages under ``<cache_root>/noaa_bluetopo``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.schemes_dir = root / "schemes"
        self.archive_dir = root / "archive"

    # --- Schemes ----------------------------------------------------------------------

    def local_schemes(self) -> list[Path]:
        """Every scheme kept, oldest first (the names sort by their timestamp)."""
        if not self.schemes_dir.exists():
            return []
        return sorted(p for p in self.schemes_dir.glob("BlueTopo_Tile_Scheme_*.gpkg") if p.is_file())

    def adopt_legacy_scheme(self, legacy_path: Path) -> Path | None:
        """Move the pre-archive ``BlueTopo_Tile_Scheme.gpkg`` into ``schemes/`` under its own name."""
        if not legacy_path.exists():
            return None
        try:
            name = scheme_table_name(legacy_path)
        except (sqlite3.Error, ValueError) as e:
            logger.warning(f"Cannot name the legacy BlueTopo scheme {legacy_path}: {e}")
            return None
        dest = self.schemes_dir / f"{name}.gpkg"
        self.schemes_dir.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            legacy_path.unlink()
        else:
            os.replace(legacy_path, dest)
        logger.info(f"BlueTopo scheme {name} moved into {self.schemes_dir}")
        return dest

    def list_remote_scheme_names(self) -> list[str]:
        """Scheme file names in NOAA's bucket (one anonymous S3 list request)."""
        import fsspec

        fs = fsspec.filesystem("s3", anon=True)
        return sorted(Path(p).name for p in fs.glob(f"{BUCKET}/{SCHEME_PREFIX}*.gpkg"))

    def refresh_scheme(self) -> Path | None:
        """Download the newest remote scheme if it is not kept yet; old schemes stay."""
        names = self.list_remote_scheme_names()
        if not names:
            return None
        latest = names[-1]
        dest = self.schemes_dir / latest
        if dest.exists():
            return dest
        self.schemes_dir.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(f".tmp.{os.getpid()}")
        logger.info(f"Downloading BlueTopo tile scheme {latest}")
        self.download(BUCKET_HTTPS + SCHEME_PREFIX + latest, tmp)
        os.replace(tmp, dest)
        return dest

    @staticmethod
    def download(url: str, dest: Path) -> str:
        """Stream `url` to `dest`; return the SHA-256 of the bytes written."""
        digest = hashlib.sha256()
        with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_S) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    digest.update(chunk)
        return digest.hexdigest()

    def find_issue(self, tile: str, vintage: str) -> TileIssue | None:
        """The scheme row that issued `vintage` of `tile`, from the newest scheme that has it."""
        for scheme in reversed(self.local_schemes()):
            issue = read_scheme(scheme).get(tile)
            if issue is not None and issue.vintage == vintage:
                return issue
        return None

    # --- Tile vintages ----------------------------------------------------------------

    def vintage_dir(self, tile: str, vintage: str) -> Path:
        return self.archive_dir / tile / vintage

    def record(self, tile: str, vintage: str) -> dict[str, Any] | None:
        path = self.vintage_dir(tile, vintage) / RECORD_NAME
        if not path.exists():
            return None
        return dict(json.loads(path.read_text()))

    def vintages(self, tile: str) -> list[str]:
        """Archived vintages of `tile` (with a record), oldest first."""
        tile_dir = self.archive_dir / tile
        if not tile_dir.exists():
            return []
        return sorted(p.name for p in tile_dir.iterdir() if (p / RECORD_NAME).exists())

    def write_record(self, tile: str, vintage: str, record: dict[str, Any]) -> None:
        directory = self.vintage_dir(tile, vintage)
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / f".{RECORD_NAME}.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, directory / RECORD_NAME)

    def geotiff_path(self, tile: str, vintage: str) -> Path | None:
        """Local raw GeoTIFF of an archived vintage, or None if it is not held here."""
        record = self.record(tile, vintage)
        if record is None or record.get("location", "local") != "local":
            return None
        path = self.vintage_dir(tile, vintage) / str(record.get("geotiff", ""))
        return path if path.is_file() else None

    def rat_path(self, tile: str, vintage: str) -> Path | None:
        record = self.record(tile, vintage)
        if record is None or not record.get("rat"):
            return None
        path = self.vintage_dir(tile, vintage) / str(record["rat"])
        return path if path.is_file() else None

    def ensure_archived(self, issue: TileIssue) -> Path:
        """The archived raw GeoTIFF of `issue`, downloaded and verified on first use.

        Raises `VintageUnavailableError` if the vintage is offloaded (fetch-back is not
        implemented yet) and `ValueError` if NOAA's bytes do not match the scheme's checksum.
        """
        vintage = issue.vintage
        if vintage is None or issue.geotiff_link is None:
            raise VintageUnavailableError(f"BlueTopo tile {issue.tile} has no GeoTIFF in {issue.scheme}")
        existing = self.geotiff_path(issue.tile, vintage)
        if existing is not None:
            return existing
        record = self.record(issue.tile, vintage)
        if record is not None and record.get("location", "local") != "local":
            raise VintageUnavailableError(
                f"BlueTopo {issue.tile}@{vintage} is offloaded to {record['location']}; fetch it back first"
            )

        final = self.vintage_dir(issue.tile, vintage)
        final.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(final.parent / f".{vintage}.lock")):
            existing = self.geotiff_path(issue.tile, vintage)
            if existing is not None:
                return existing
            tmp = final.parent / f".tmp-{vintage}-{os.getpid()}"
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir()
            try:
                logger.info(f"Archiving BlueTopo {issue.tile}@{vintage} from {issue.geotiff_link}")
                tif = tmp / issue.geotiff_name
                sha = self.download(issue.geotiff_link, tif)
                if issue.geotiff_sha256 and sha != issue.geotiff_sha256:
                    raise ValueError(
                        f"BlueTopo {issue.tile}: SHA-256 {sha} does not match "
                        f"the scheme's {issue.geotiff_sha256}"
                    )
                rat_name = None
                rat_sha = None
                if issue.rat_link:
                    rat_name = Path(issue.rat_link).name
                    try:
                        rat_sha = self.download(issue.rat_link, tmp / rat_name)
                        if issue.rat_sha256 and rat_sha != issue.rat_sha256:
                            logger.warning(f"BlueTopo {issue.tile}: RAT checksum mismatch; RAT not archived")
                            (tmp / rat_name).unlink()
                            rat_name = rat_sha = None
                    except requests.RequestException as e:
                        logger.warning(
                            f"BlueTopo {issue.tile}: RAT download failed ({e}); archived without it"
                        )
                        rat_name = rat_sha = None
                record = {
                    "source": SOURCE,
                    "item": issue.tile,
                    "vintage": vintage,
                    "delivered_date": issue.delivered_date,
                    "scheme": issue.scheme,
                    "upstream_url": issue.geotiff_link,
                    "geotiff": issue.geotiff_name,
                    "sha256": sha,
                    "rat": rat_name,
                    "rat_url": issue.rat_link,
                    "rat_sha256": rat_sha,
                    "bytes": tif.stat().st_size,
                    "fetched_at": _now(),
                    "location": "local",
                }
                (tmp / RECORD_NAME).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
                if final.exists():
                    # A legacy label or an offload stub: keep its files, add the raw data.
                    for item in tmp.iterdir():
                        os.replace(item, final / item.name)
                    tmp.rmdir()
                else:
                    os.replace(tmp, final)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        path = self.geotiff_path(issue.tile, vintage)
        if path is None:
            raise VintageUnavailableError(f"BlueTopo {issue.tile}@{vintage} did not archive")
        return path
