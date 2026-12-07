"""NOAA VDatum offsets, cached per VDatum release.

NOAA's web API (`VDatumResolver.VDATUM_API`) answers only with the current VDatum release
and does not say which one. The release is read from the ``DC.version`` meta tag of
`VDATUM_PAGE` at most once a day, together with one fixed *canary* conversion. A canary
answer that changes while ``DC.version`` does not is recorded as a new release
``<version>+<YYYYMMDD>``, so a silent restatement is not mixed with the data it replaced.

Offsets are cached in ``vdatum.sqlite``, table ``vdatum_offsets_v3``, keyed by offset type,
release and point. Rows are insert-only: a new release adds rows and keeps the old ones.
A lookup pinned to an older release reads only the cache, because the API cannot answer for
it, and raises `VDatumReleaseUnavailableError` on a miss.

The pre-release table ``vdatum_offsets`` (offset types with a ``_v2`` suffix, no release) is
left untouched; ``cache_manager --migrate-vintages`` copies its rows into the new table under
a release named by the operator.
"""

import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests  # type: ignore

from .config import get_cache_root

logger = logging.getLogger(__name__)

# Respects TOPOBATHYKIT_CACHE_DIR so the db lands on the mounted volume in Docker
VDATUM_CACHE_DIR = get_cache_root()
VDATUM_DB_PATH = VDATUM_CACHE_DIR / "vdatum.sqlite"

# Geoid model of every conversion requested here (the API's default, and named explicitly
# for ellipsoid heights). Recorded with each offset and in product vintage sets.
GEOID = "geoid18"

VDATUM_PAGE = "https://vdatum.noaa.gov/vdatumweb/"
_DC_VERSION_RE = re.compile(r'name="DC\.version"\s+content="Version\s+([0-9][0-9A-Za-z.\-]*)')

# Release check interval, and the retry interval after a failed check.
RELEASE_TTL_S = 24 * 3600.0
RELEASE_RETRY_S = 3600.0
# Fixed canary point (Fishers Island Sound; MLLW to NAVD88 is -0.552 m in release 4.8).
CANARY_LAT = 41.25
CANARY_LON = -72.0
CANARY_TOLERANCE_M = 0.0005

# Pre-release offset types, as stored in the legacy table, and their new names.
LEGACY_OFFSET_TYPES = {
    "navd88_lmsl_v2": "navd88_lmsl",
    "mllw_navd88_v2": "mllw_navd88",
    "ellipsoid_navd88_v2": "ellipsoid_navd88",
    "egm2008_navd88_v2": "egm2008_navd88",
}

_DDL = (
    # Pre-release table, kept read-only for `cache_manager --migrate-vintages`.
    """
    CREATE TABLE IF NOT EXISTS vdatum_offsets (
        offset_type TEXT,
        lat REAL,
        lon REAL,
        offset REAL,
        PRIMARY KEY (offset_type, lat, lon)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS vdatum_offsets_v3 (
        offset_type TEXT NOT NULL,
        release TEXT NOT NULL,
        geoid TEXT,
        lat REAL NOT NULL,
        lon REAL NOT NULL,
        offset REAL NOT NULL,
        uncertainty REAL,
        fetched_at TEXT,
        inferred INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (offset_type, release, lat, lon)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS vdatum_releases (
        release TEXT PRIMARY KEY,
        dc_version TEXT,
        canary_offset REAL,
        canary_uncertainty REAL,
        first_seen TEXT,
        last_seen TEXT,
        inferred INTEGER NOT NULL DEFAULT 0
    )
    """,
)


def _connect(timeout: float = 30.0) -> sqlite3.Connection:
    return sqlite3.connect(VDATUM_DB_PATH, timeout=timeout)


def _connect_and_create(timeout: float) -> None:
    with _connect(timeout) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        for ddl in _DDL:
            conn.execute(ddl)


def _init_db() -> None:
    """Initialize the SQLite WAL database and layout schemas."""
    VDATUM_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        _connect_and_create(timeout=30.0)
    except sqlite3.OperationalError as e:
        if "locked" not in str(e):
            raise
        # Stale WAL/SHM files from a killed container; safe to remove since the
        # previous process is gone and the kernel has already released its locks.
        for suffix in ("-shm", "-wal"):
            stale = Path(str(VDATUM_DB_PATH) + suffix)
            if stale.exists():
                stale.unlink(missing_ok=True)
        _connect_and_create(timeout=30.0)


_db_ready: set[str] = set()


def _ensure_db() -> None:
    """Create the tables once per database path (tests point VDATUM_DB_PATH elsewhere)."""
    key = str(VDATUM_DB_PATH)
    if key in _db_ready:
        return
    _init_db()
    _db_ready.add(key)


# Initialize on module load
try:
    _ensure_db()
except sqlite3.Error as e:
    logger.warning(f"Failed to initialize VDatum SQLite cache: {e}")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class VDatumError(Exception):
    """Base class for VDatum errors."""

    pass


class VDatumNoDataError(VDatumError):
    """Raised when VDatum returns a NoData value (outside valid region)."""

    pass


class VDatumUnavailableError(VDatumError):
    """Raised when the VDatum API stays unreachable (timeouts, 5xx) after bounded retries.

    Unlike `VDatumNoDataError`, this says nothing about the location, so callers
    should treat it as transient rather than as a lack of coverage.
    """


class VDatumReleaseUnavailableError(VDatumError):
    """A pinned VDatum release has no cached offset for the point, and the API cannot give one."""


# Bounded retry for the VDatum API. Worst case per request with the defaults:
# 3 attempts x 10 s read timeout + 2 s + 4 s backoff = 36 s.
VDATUM_TIMEOUT_S = 10.0
VDATUM_BACKOFF_S = 2.0
_VDATUM_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


def _vdatum_max_attempts() -> int:
    """Number of VDatum API attempts, from TOPOBATHY_VDATUM_ATTEMPTS (default 3, minimum 1)."""
    try:
        return max(1, int(os.environ.get("TOPOBATHY_VDATUM_ATTEMPTS", "3")))
    except ValueError:
        return 3


def _params(offset_type: str, lat: float, lon: float) -> dict[str, Any]:
    """API parameters converting height 0 in the source frame of `offset_type`."""
    params: dict[str, Any] = {
        "s_x": lon,
        "s_y": lat,
        "s_z": 0.0,
        "s_h_frame": "NAD83_2011",
        "t_h_frame": "NAD83_2011",
        "region": "contiguous",
        "result_format": "json",
    }
    if offset_type == "navd88_lmsl":
        params.update({"s_v_frame": "NAVD88", "t_v_frame": "LMSL"})
    elif offset_type == "mllw_navd88":
        params.update({"s_v_frame": "MLLW", "t_v_frame": "NAVD88"})
    elif offset_type == "ellipsoid_navd88":
        params.update({"s_v_frame": "NAD83_2011", "t_v_frame": "NAVD88", "t_v_geoid": GEOID})
    elif offset_type == "egm2008_navd88":
        params.update(
            {
                "s_h_frame": "WGS84_G1674",  # EGM2008 implies WGS84 usually
                "s_v_frame": "EGM2008",
                "s_v_geoid": "egm2008",
                "t_v_frame": "NAVD88",
            }
        )
    else:
        raise ValueError(f"Unknown VDatum offset type: {offset_type}")
    return params


# --- API ------------------------------------------------------------------------------


def _get_session() -> requests.Session:
    """Creates a session for VDatum API calls.

    Retries are handled in `_get_json` rather than by a urllib3 adapter, so
    that timeouts are retried a bounded number of times and not multiplied
    by a second retry layer.
    """
    session = requests.Session()
    ua = (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (HTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
    session.headers.update({"User-Agent": ua})
    return session


def _check_frames(params: dict[str, Any], data: Any) -> None:
    """Raise if VDatum converted between other frames than the ones requested.

    The API ignores parameters it does not recognise and falls back to its
    default conversion (NAVD88 to MLLW) without an error. Requests once used
    the names `s_vframe` and `t_vframe`, so every offset was that default:
    +0.52 m at Fishers Island where MLLW to NAVD88 is -0.52 m. The response
    echoes the frames it used; a mismatch is now an error, not an offset.
    """
    if not isinstance(data, dict):
        return
    for key in ("s_v_frame", "t_v_frame"):
        want, got = params.get(key), data.get(key)
        if want is not None and got is not None and str(got).upper() != str(want).upper():
            raise VDatumError(f"VDatum converted {key}={got}, not the requested {want}: {params}")


def _get_json(params: dict[str, Any]) -> Any:
    """GET the VDatum API and return the decoded JSON body.

    Timeouts, connection errors and retryable HTTP statuses are retried with
    exponential backoff up to `_vdatum_max_attempts()` attempts, after which
    `VDatumUnavailableError` is raised. Other HTTP errors raise immediately.
    """
    attempts = _vdatum_max_attempts()
    session = _get_session()
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = session.get(VDatumResolver.VDATUM_API, params=params, timeout=VDATUM_TIMEOUT_S)
            response.raise_for_status()
            data = response.json()
            _check_frames(params, data)
            return data
        except (requests.Timeout, requests.ConnectionError) as e:
            last_exc = e
        except requests.HTTPError as e:
            status = getattr(e.response, "status_code", None)
            if status not in _VDATUM_RETRY_STATUS:
                raise
            last_exc = e

        if attempt < attempts:
            delay = VDATUM_BACKOFF_S * (2 ** (attempt - 1))
            logger.warning(
                f"VDatum API attempt {attempt}/{attempts} failed ({type(last_exc).__name__}: "
                f"{last_exc}); retrying in {delay:.0f} s"
            )
            time.sleep(delay)

    raise VDatumUnavailableError(
        f"VDatum API unavailable after {attempts} attempt(s): {type(last_exc).__name__}: {last_exc}"
    ) from last_exc


def _optional_float(value: Any) -> float | None:
    try:
        return None if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return None


def _convert(params: dict[str, Any]) -> tuple[float, float | None, str | None]:
    """One API conversion of height 0: (target height, uncertainty, geoid)."""
    data = _get_json(params)
    if not isinstance(data, dict) or "t_z" not in data:
        raise ValueError(f"VDatum API returned no elevation data: {data}")
    val = float(data["t_z"])
    if val < -90000.0 or val > 90000.0:
        raise VDatumNoDataError(f"VDatum API returned NoData value: {val}")
    geoid = data.get("t_v_geoid") or data.get("s_v_geoid")
    return val, _optional_float(data.get("uncertainty")), str(geoid) if geoid else None


# --- Release --------------------------------------------------------------------------

_release_lock = threading.Lock()
_release_memo: dict[str, Any] = {"release": None, "next_check": 0.0}


class _ReleaseFallbackError(Exception):
    """The release check failed; carries the last stored release."""

    def __init__(self, release: str) -> None:
        super().__init__(release)
        self.release = release


def _probe_dc_version() -> str:
    """The VDatum release published on the web tool's page, e.g. ``4.8``."""
    response = requests.get(VDATUM_PAGE, timeout=VDATUM_TIMEOUT_S)
    response.raise_for_status()
    match = _DC_VERSION_RE.search(response.text)
    if not match:
        raise VDatumError(f"No DC.version tag on {VDATUM_PAGE}")
    return match.group(1).rstrip(".")


def _record_release(dc_version: str, canary: float, canary_unc: float | None, today: str) -> str:
    """Record one release check and return the release it identifies.

    The newest release with this ``dc_version`` is reused while the canary agrees with it,
    or while it has no canary yet (a release inferred by `copy_legacy_offsets`). A canary
    change without a version change adds the release ``<dc_version>+<today>``.
    """
    _ensure_db()
    now = _now()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT release, canary_offset FROM vdatum_releases WHERE dc_version=? "
            "ORDER BY first_seen, release",
            (dc_version,),
        ).fetchall()
        if rows:
            release, stored = rows[-1]
            if stored is None or abs(float(stored) - canary) <= CANARY_TOLERANCE_M:
                conn.execute(
                    "UPDATE vdatum_releases SET last_seen=?, canary_offset=?, "
                    "canary_uncertainty=COALESCE(canary_uncertainty, ?) WHERE release=?",
                    (now, canary, canary_unc, release),
                )
                return str(release)
            release = f"{dc_version}+{today}"
            logger.warning(
                f"VDatum canary changed from {stored} to {canary} m without a version change; "
                f"recording release {release}"
            )
        else:
            release = dc_version
        conn.execute(
            "INSERT OR IGNORE INTO vdatum_releases "
            "(release, dc_version, canary_offset, canary_uncertainty, first_seen, last_seen) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (release, dc_version, canary, canary_unc, now, now),
        )
        return release


def _last_stored_release() -> str | None:
    _ensure_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT release FROM vdatum_releases ORDER BY last_seen DESC, first_seen DESC LIMIT 1"
        ).fetchone()
    return str(row[0]) if row else None


def _check_release() -> str:
    """Read the published release and the canary; on failure raise `_ReleaseFallbackError`."""
    try:
        dc_version = _probe_dc_version()
        canary, canary_unc, _ = _convert(_params("mllw_navd88", CANARY_LAT, CANARY_LON))
        return _record_release(dc_version, canary, canary_unc, datetime.now(UTC).strftime("%Y%m%d"))
    except Exception as e:
        fallback = _last_stored_release()
        if fallback is None:
            raise VDatumUnavailableError(f"VDatum release unknown and the check failed: {e}") from e
        logger.warning(f"VDatum release check failed ({e}); using the last known release {fallback}")
        raise _ReleaseFallbackError(fallback) from e


def current_release() -> str:
    """The VDatum release the API serves now, checked at most once a day.

    ``TOPOBATHY_VDATUM_RELEASE`` overrides the check (offline use and tests).
    """
    override = os.environ.get("TOPOBATHY_VDATUM_RELEASE")
    if override:
        return override
    with _release_lock:
        now = time.monotonic()
        if _release_memo["release"] is not None and now < _release_memo["next_check"]:
            return str(_release_memo["release"])
        try:
            release = _check_release()
            _release_memo["next_check"] = now + RELEASE_TTL_S
        except _ReleaseFallbackError as fb:
            release = fb.release
            _release_memo["next_check"] = now + RELEASE_RETRY_S
        _release_memo["release"] = release
        return release


def vintage(release: str | None = None) -> dict[str, str]:
    """The ``vdatum`` entry of a vintage set."""
    return {"release": release or current_release(), "geoid": GEOID}


# --- Offsets --------------------------------------------------------------------------


def _read_offset(offset_type: str, release: str, lat: float, lon: float) -> float | None:
    try:
        _ensure_db()
        with _connect() as conn:
            row = conn.execute(
                "SELECT offset FROM vdatum_offsets_v3 WHERE offset_type=? AND release=? AND lat=? AND lon=?",
                (offset_type, release, lat, lon),
            ).fetchone()
        return None if row is None else float(row[0])
    except sqlite3.Error as e:
        logger.debug(f"SQLite read bypassed for ({lat},{lon}): {e}")
        return None


def _write_offset(
    offset_type: str,
    release: str,
    lat: float,
    lon: float,
    value: float,
    uncertainty: float | None,
    geoid: str | None,
) -> None:
    try:
        _ensure_db()
        with _connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO vdatum_offsets_v3 "
                "(offset_type, release, geoid, lat, lon, offset, uncertainty, fetched_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (offset_type, release, geoid or GEOID, lat, lon, value, uncertainty, _now()),
            )
    except sqlite3.Error as e:
        logger.debug(f"SQLite write bypassed for ({lat},{lon}): {e}")


@lru_cache(maxsize=4096)
def _offset_memo(offset_type: str, release: str, cache_only: bool, lat: float, lon: float) -> float:
    cached = _read_offset(offset_type, release, lat, lon)
    if cached is not None:
        return cached
    if cache_only:
        raise VDatumReleaseUnavailableError(
            f"No cached {offset_type} offset at ({lat}, {lon}) for VDatum release {release}; "
            f"the API serves only release {current_release()}"
        )
    try:
        value, uncertainty, geoid = _convert(_params(offset_type, lat, lon))
    except VDatumNoDataError:
        raise
    except Exception as e:
        logger.error(f"VDatum {offset_type} conversion failed for ({lat}, {lon}): {e}")
        raise
    _write_offset(offset_type, release, lat, lon, value, uncertainty, geoid)
    return value


def clear_memo() -> None:
    """Forget the in-process release and offset memos (tests, or after a relabel)."""
    with _release_lock:
        _release_memo["release"] = None
        _release_memo["next_check"] = 0.0
    _offset_memo.cache_clear()


def get_offset(offset_type: str, lat: float, lon: float, release: str | None = None) -> float:
    """Offset of `offset_type` at a point, for `release` (default: the current release)."""
    current = current_release()
    target = current if release is None else release
    return _offset_memo(offset_type, target, target != current, lat, lon)


def get_robust_offset(
    offset_type: str,
    lat: float,
    lon: float,
    release: str | None = None,
    search_radius: float = 0.05,
    steps: int = 5,
    cache_only: bool = False,
) -> float:
    """Offset at a point or, where VDatum has no data there, the mean of the nearest ring.

    Rings of 8 points at `search_radius / steps` spacing are tried outward. The release is
    resolved once, so every point comes from one release. A release other than the current
    one, or `cache_only`, reads only the cache.
    """
    current = current_release()
    target = current if release is None else release
    only_cache = cache_only or target != current
    # Reading only the cache, a missing point counts as no data: points without VDatum data
    # are never cached, so the search over cached points returns what the original search
    # returned. Nothing cached at all means the release is not available here.
    skipped: tuple[type[Exception], ...] = (
        (VDatumNoDataError, VDatumReleaseUnavailableError) if only_cache else (VDatumNoDataError,)
    )
    missing: list[Exception] = []

    def _one(t_lat: float, t_lon: float) -> float:
        try:
            return _offset_memo(offset_type, target, only_cache, t_lat, t_lon)
        except VDatumReleaseUnavailableError as e:
            missing.append(e)
            raise

    try:
        return float(_one(lat, lon))
    except skipped:
        pass

    step_deg = search_radius / steps
    ring = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    for r in range(1, steps + 1):
        curr_dist = r * step_deg
        valid_vals = []
        for dy, dx in ring:
            try:
                valid_vals.append(_one(lat + dy * curr_dist, lon + dx * curr_dist))
            except skipped:
                continue
        if valid_vals:
            return float(sum(valid_vals) / len(valid_vals))

    if missing:
        raise VDatumReleaseUnavailableError(
            f"No cached {offset_type} offset within {search_radius} deg of ({lat}, {lon}) "
            f"for VDatum release {target}"
        )
    raise VDatumNoDataError(f"VDatum robust search failed within {search_radius} deg of ({lat}, {lon})")


def applied_offset_attrs(
    offset_type: str, offset: float, lat: float, lon: float, release: str
) -> dict[str, Any]:
    """Dataset attributes recording a VDatum offset baked into the data."""
    return {
        "vdatum_release": release,
        "vdatum_geoid": GEOID,
        "vdatum_offset_type": offset_type,
        "vdatum_offset": float(offset),
        "vdatum_lat": float(lat),
        "vdatum_lon": float(lon),
    }


def reoffset(attrs: dict[str, Any], release: str | None = None) -> tuple[float, dict[str, Any]] | None:
    """Correction from the release baked into a dataset to `release` (default: current).

    Returns ``(delta, new_attrs)``: add `delta` to the data and update its attributes with
    `new_attrs`. Returns None when the attributes record no offset (none was applied, or the
    cache predates release tracking) or the release already matches. The offset is
    recomputed by the same robust search at the same point, so the correction is exact.
    """
    baked = attrs.get("vdatum_release")
    offset_type = attrs.get("vdatum_offset_type")
    if not baked or not offset_type or "vdatum_offset" not in attrs:
        return None
    target = release if release is not None else current_release()
    if target == baked:
        return None
    lat, lon = float(attrs["vdatum_lat"]), float(attrs["vdatum_lon"])
    new = get_robust_offset(str(offset_type), lat, lon, release=release)
    delta = new - float(attrs["vdatum_offset"])
    return delta, applied_offset_attrs(str(offset_type), new, lat, lon, target)


UNLABELED = "unlabeled"


def vintage_of(attrs: dict[str, Any], shifted: bool = False) -> dict[str, str] | None:
    """The ``vdatum`` vintage-set entry for a dataset, or None if no offset was applied.

    `shifted` says the dataset is known to carry an offset even without attributes (every
    cached BAG does). Data shifted before release tracking is labeled `UNLABELED` until
    ``cache_manager --migrate-vintages`` annotates it.
    """
    if attrs.get("vdatum_release"):
        return {"release": str(attrs["vdatum_release"]), "geoid": str(attrs.get("vdatum_geoid", GEOID))}
    if shifted or "vdatum_offset" in attrs:
        return {"release": UNLABELED, "geoid": GEOID}
    return None


def combine_vintages(entries: list[dict[str, str]]) -> dict[str, str] | None:
    """One ``vdatum`` vintage-set entry for several datasets.

    Mixed releases (for example a relabeled and an unlabeled BAG) are listed, comma
    separated, so the record stays honest; such a set cannot be used as a pin.
    """
    if not entries:
        return None
    releases = sorted({e["release"] for e in entries})
    geoids = sorted({e.get("geoid", GEOID) for e in entries})
    return {"release": ",".join(releases), "geoid": ",".join(geoids)}


def pinned_release(pin: dict[str, dict[str, str]] | None) -> str | None:
    """The VDatum release a vintage-set pin names, or None for an unpinned request."""
    if not pin or "vdatum" not in pin:
        return None
    release = pin["vdatum"].get("release")
    if not release or "," in release or release == UNLABELED:
        from .vintages import VintagePinError

        raise VintagePinError(f"Vintage set names no single labeled VDatum release: {pin['vdatum']}")
    return release


def _getter(offset_type: str) -> Callable[..., float]:
    def get(lat: float, lon: float, release: str | None = None) -> float:
        return get_offset(offset_type, lat, lon, release)

    return get


def _robust_getter(offset_type: str) -> Callable[..., float]:
    def get(
        lat: float, lon: float, search_radius: float = 0.05, steps: int = 5, release: str | None = None
    ) -> float:
        return get_robust_offset(offset_type, lat, lon, release, search_radius, steps)

    return get


class VDatumResolver:
    """
    Resolves vertical datum offsets between NAVD88 and Local Mean Sea Level (LMSL)
    using NOAA's VDatum API. Supports GEOID18 for Ellipsoid to NAVD88 conversions.

    Offsets are signed so that ``target height = source height + offset``. Every getter
    takes an optional ``release``; omitted, the current VDatum release is used.
    """

    VDATUM_API = "https://vdatum.noaa.gov/vdatumweb/api/convert"

    get_navd88_to_lmsl_offset = staticmethod(_getter("navd88_lmsl"))
    get_mllw_to_navd88_offset = staticmethod(_getter("mllw_navd88"))
    get_ellipsoid_to_navd88_offset = staticmethod(_getter("ellipsoid_navd88"))
    get_egm2008_to_navd88_offset = staticmethod(_getter("egm2008_navd88"))
    get_robust_ellipsoid_to_navd88_offset = staticmethod(_robust_getter("ellipsoid_navd88"))
    get_robust_mllw_to_navd88_offset = staticmethod(_robust_getter("mllw_navd88"))


def copy_legacy_offsets(release: str) -> int:
    """Copy the pre-release table into `release`, marked inferred; return the rows copied.

    The legacy rows carry no release, so the operator names the one they came from. The
    legacy table is not changed. The release is recorded as inferred, without a canary,
    so the next check adopts it while the API still serves that version.
    """
    _ensure_db()
    copied = 0
    now = _now()
    with _connect() as conn:
        for legacy, new in LEGACY_OFFSET_TYPES.items():
            cur = conn.execute(
                "INSERT OR IGNORE INTO vdatum_offsets_v3 "
                "(offset_type, release, geoid, lat, lon, offset, uncertainty, fetched_at, inferred) "
                "SELECT ?, ?, ?, lat, lon, offset, NULL, NULL, 1 FROM vdatum_offsets WHERE offset_type=?",
                (new, release, GEOID, legacy),
            )
            copied += max(cur.rowcount, 0)
        conn.execute(
            "INSERT OR IGNORE INTO vdatum_releases (release, dc_version, first_seen, last_seen, inferred) "
            "VALUES (?, ?, ?, ?, 1)",
            (release, release.split("+", 1)[0], now, now),
        )
    clear_memo()
    return copied
