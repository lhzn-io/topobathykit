"""Persistent manifest of cached STAC assets and of searches that found nothing.

Several processes share one manifest file: the service, its hydration job and each
cell's worker. A writer takes an exclusive lock on a sidecar ``<name>.lock`` file,
reads the manifest, changes it and replaces it in one step (temporary file in the
same directory, ``fsync``, ``os.replace``), so a reader always opens a complete file
and a writer killed partway through leaves the previous version in place.

Older versions rewrote the file in place (seek, dump, truncate). A writer stopped
after writing a shorter manifest but before truncating left a complete manifest
followed by the tail of the longer one, which no JSON parser accepts; every later
read and write then failed. Such a file is recovered here: its first complete JSON
object is kept and written back.
"""

import contextlib
import fcntl
import json
import logging
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _empty() -> dict[str, list[dict[str, Any]]]:
    return {"items": [], "searches": []}


class OfflineManifest:
    """
    Process-safe persistent manifest for tracking cached STAC assets.
    Maps spatial bounds/collections to Asset URLs, enabling offline lookup.
    """

    def __init__(self, cache_dir: Path, filename: str = "stac_manifest.json") -> None:
        self.manifest_path = cache_dir / filename
        self.lock_path = cache_dir / f"{filename}.lock"
        self._ensure_manifest()

    # -- storage -----------------------------------------------------------------

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold the exclusive writer lock (a sidecar file, since replacing swaps inodes)."""
        with open(self.lock_path, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _write(self, data: dict[str, Any]) -> None:
        """Replace the manifest with `data` in one step. Call with the lock held."""
        fd, tmp = tempfile.mkstemp(
            dir=self.manifest_path.parent, prefix=f".{self.manifest_path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.manifest_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    def _read(self) -> dict[str, Any]:
        """Return the manifest, recovering (under the lock) one left corrupt by an older writer."""
        try:
            text = self.manifest_path.read_text()
        except FileNotFoundError:
            return _empty()
        try:
            data: dict[str, Any] = json.loads(text)
            return data
        except json.JSONDecodeError:
            pass
        with self._locked():
            return self._recover()

    def _recover(self) -> dict[str, Any]:
        """Keep the first complete JSON object of a corrupt manifest and write it back.

        Call with the lock held. Rereads the file first, since another process may have
        repaired it while this one waited for the lock.
        """
        try:
            text = self.manifest_path.read_text()
        except FileNotFoundError:
            return _empty()
        try:
            data: dict[str, Any] = json.loads(text)
            return data
        except json.JSONDecodeError:
            pass
        try:
            obj, end = json.JSONDecoder().raw_decode(text)
        except json.JSONDecodeError:
            obj, end = None, 0
        if isinstance(obj, dict):
            data = obj
            logger.warning(
                f"Manifest {self.manifest_path} had {len(text) - end} bytes after its JSON "
                f"(an interrupted rewrite); kept the first {end} bytes "
                f"({len(data.get('items', []))} items, {len(data.get('searches', []))} searches)"
            )
        else:
            data = _empty()
            logger.warning(f"Manifest {self.manifest_path} was unreadable; starting an empty one")
        data.setdefault("items", [])
        data.setdefault("searches", [])
        self._write(data)
        return data

    def _load_for_update(self) -> dict[str, Any]:
        """Read the manifest for a change. Call with the lock held."""
        try:
            text = self.manifest_path.read_text()
        except FileNotFoundError:
            return _empty()
        try:
            data: dict[str, Any] = json.loads(text)
            return data
        except json.JSONDecodeError:
            return self._recover()

    def _ensure_manifest(self) -> None:
        if self.manifest_path.exists():
            return
        with self._locked():
            if not self.manifest_path.exists():
                self._write(_empty())

    # -- items -------------------------------------------------------------------

    def add_item(
        self, collection_id: str, bbox: tuple, asset_href: str, properties: dict | None = None
    ) -> None:
        """
        Records a STAC item in the manifest.
        """
        entry = {
            "collection": collection_id,
            "bbox": bbox,  # [minx, miny, maxx, maxy]
            "href": asset_href,
            "properties": properties or {},
        }

        try:
            with self._locked():
                data = self._load_for_update()

                # Check for duplicate (by Base URL - ignoring SAS tokens)
                # This prevents accumulation of the same asset with different expiring signatures.
                asset_base = asset_href.split("?")[0]

                existing_idx = None
                for i, x in enumerate(data["items"]):
                    if x["href"].split("?")[0] == asset_base:
                        existing_idx = i
                        break

                if existing_idx is not None:
                    data["items"][existing_idx] = entry
                else:
                    data["items"].append(entry)

                self._write(data)
        except Exception as e:
            logger.error(f"Failed to update manifest: {e}")

    def find_items(self, collection_id: str, search_bbox: tuple) -> list[dict]:
        """
        Finds items in the manifest that intersect the search_bbox.
        search_bbox: (minx, miny, maxx, maxy)
        """
        try:
            data = self._read()

            matches = []
            s_minx, s_miny, s_maxx, s_maxy = search_bbox

            for item in data.get("items", []):
                if item["collection"] != collection_id and collection_id != "*":
                    continue

                # Intersect Check
                i_minx, i_miny, i_maxx, i_maxy = item["bbox"]

                # Standard AABB intersection
                if i_minx <= s_maxx and i_maxx >= s_minx and i_miny <= s_maxy and i_maxy >= s_miny:
                    matches.append(item)

            return matches

        except Exception as e:
            logger.error(f"Failed to read manifest: {e}")
            return []

    def remove_item_by_href(self, href: str) -> None:
        """
        Removes an item from the manifest by matching the base URL (ignoring tokens).
        """
        try:
            target_base = href.split("?")[0]

            with self._locked():
                data = self._load_for_update()

                original_len = len(data.get("items", []))
                # Filter out matching items
                data["items"] = [x for x in data.get("items", []) if x["href"].split("?")[0] != target_base]

                if len(data["items"]) < original_len:
                    logger.debug(f"Removed {original_len - len(data['items'])} stale items from manifest.")
                    self._write(data)
        except Exception as e:
            logger.error(f"Failed to remove item from manifest: {e}")

    # -- negative cache ----------------------------------------------------------

    def record_search(self, collection_id: str, bbox: tuple, found_count: int) -> None:
        """
        Records a search result. Useful for Negative Caching (recording 0 results).
        """
        # Only record empty searches for now to save space/complexity
        if found_count > 0:
            return

        entry = {
            "collection": collection_id,
            "bbox": bbox,
            "found": 0,
        }

        try:
            with self._locked():
                data = self._load_for_update()

                if "searches" not in data:
                    data["searches"] = []

                # Naive append for now. Could implement spatially merging bboxes later.
                # Check for exact duplicate to avoid spam
                is_duplicate = False
                for s in data["searches"]:
                    if s["collection"] == collection_id and s["bbox"] == list(bbox) and s["found"] == 0:
                        is_duplicate = True
                        break

                if not is_duplicate:
                    data["searches"].append(entry)
                    self._write(data)
        except Exception as e:
            logger.error(f"Failed to record search in manifest: {e}")

    def has_no_coverage(self, collection_id: str, search_bbox: tuple) -> bool:
        """
        Checks if the search_bbox is strictly contained within a previously searched
        region that returned 0 results.
        """
        try:
            data = self._read()

            s_minx, s_miny, s_maxx, s_maxy = search_bbox

            for s in data.get("searches", []):
                if s["collection"] != collection_id:
                    continue
                if s["found"] != 0:
                    continue

                # Check Containment: Is search_bbox INSIDE the empty_bbox?
                e_minx, e_miny, e_maxx, e_maxy = s["bbox"]

                if s_minx >= e_minx and s_maxx <= e_maxx and s_miny >= e_miny and s_maxy <= e_maxy:
                    return True

            return False

        except Exception as e:
            logger.error(f"Failed to check negative cache: {e}")
            return False
