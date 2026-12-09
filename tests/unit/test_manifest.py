"""
Tests that the STAC manifest survives interrupted and concurrent writers.

Background: the manifest was rewritten in place (seek, dump, truncate). A writer
stopped after writing a shorter manifest but before truncating left a complete
manifest followed by the tail of the longer one. A deployed cache held such a file
for a month: every read and write failed with "Extra data", so the negative cache
and new items were silently lost. Writes now replace the file in one step, and a
file left corrupt by an older writer is recovered.
"""

import json
import multiprocessing
from pathlib import Path
from typing import TextIO
from unittest.mock import patch

import pytest

from topobathykit.manifest import OfflineManifest

COLLECTION = "3dep-seamless"


def _search_bbox(i: int) -> tuple[float, float, float, float]:
    west = -70.0 + 0.05 * i
    return (west, 39.9, west + 0.06, 39.96)


def test_shrinking_write_leaves_valid_json(tmp_path: Path) -> None:
    """Removing items rewrites a shorter file with nothing left over."""
    manifest = OfflineManifest(tmp_path)
    for i in range(20):
        manifest.add_item(COLLECTION, _search_bbox(i), f"https://example.org/tile_{i}.tif?sig=abc")
    for i in range(19):
        manifest.remove_item_by_href(f"https://example.org/tile_{i}.tif")

    data = json.loads(manifest.manifest_path.read_text())
    assert [x["href"] for x in data["items"]] == ["https://example.org/tile_19.tif?sig=abc"]


def test_trailing_bytes_are_recovered(tmp_path: Path) -> None:
    """A manifest followed by an older manifest's tail is read, and repaired, as the first."""
    manifest = OfflineManifest(tmp_path)
    for i in range(3):
        manifest.record_search(COLLECTION, _search_bbox(i), 0)
    good = manifest.manifest_path.read_text()
    # What an in-place rewrite stopped before its truncate leaves behind.
    manifest.manifest_path.write_text(good + '],\n      "found": 0\n    }\n  ]\n}')

    assert manifest.has_no_coverage(COLLECTION, _search_bbox(1))
    assert json.loads(manifest.manifest_path.read_text()) == json.loads(good)

    manifest.record_search(COLLECTION, _search_bbox(3), 0)
    assert len(json.loads(manifest.manifest_path.read_text())["searches"]) == 4


def test_unreadable_manifest_starts_empty(tmp_path: Path) -> None:
    """A file with no complete JSON object is replaced by an empty manifest, once."""
    manifest = OfflineManifest(tmp_path)
    manifest.manifest_path.write_text('{"items": [{"collec')

    assert manifest.find_items("*", (-180, -90, 180, 90)) == []
    manifest.add_item(COLLECTION, _search_bbox(0), "https://example.org/a.tif")
    assert len(json.loads(manifest.manifest_path.read_text())["items"]) == 1


def test_no_temporary_files_left(tmp_path: Path) -> None:
    manifest = OfflineManifest(tmp_path)
    for i in range(5):
        manifest.record_search(COLLECTION, _search_bbox(i), 0)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["stac_manifest.json", "stac_manifest.json.lock"]


def _record_many(cache_dir: str, worker: int, count: int) -> None:
    manifest = OfflineManifest(Path(cache_dir))
    for i in range(count):
        manifest.record_search(COLLECTION, _search_bbox(1000 * worker + i), 0)
        if i % 5 == 0:
            manifest.add_item(COLLECTION, _search_bbox(i), f"https://example.org/w{worker}_{i}.tif")
            manifest.remove_item_by_href(f"https://example.org/w{worker}_{i}.tif")


def test_interrupted_write_keeps_previous_manifest(tmp_path: Path) -> None:
    """A writer that dies after its dump, before finishing the write, leaves a valid manifest.

    The dump here writes the whole shorter manifest and then stops, as the writer that
    corrupted the deployed file did.
    """
    manifest = OfflineManifest(tmp_path)
    for i in range(10):
        manifest.add_item(COLLECTION, _search_bbox(i), f"https://example.org/tile_{i}.tif")
    before = json.loads(manifest.manifest_path.read_text())

    def dump_then_die(obj: object, fp: TextIO, **kwargs: object) -> None:
        fp.write(json.dumps(obj, indent=2))
        fp.flush()
        raise KeyboardInterrupt  # stands in for a worker terminated mid-write

    with patch("topobathykit.manifest.json.dump", dump_then_die), pytest.raises(KeyboardInterrupt):
        manifest.remove_item_by_href("https://example.org/tile_0.tif")

    assert json.loads(manifest.manifest_path.read_text()) == before


def test_concurrent_writers_lose_nothing(tmp_path: Path) -> None:
    """Four processes appending and shrinking at once keep every search and a valid file."""
    workers, count = 4, 40
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_record_many, args=(str(tmp_path), w, count)) for w in range(workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=120)
        assert p.exitcode == 0

    data = json.loads((tmp_path / "stac_manifest.json").read_text())
    assert len(data["searches"]) == workers * count
    assert data["items"] == []
