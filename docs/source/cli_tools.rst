CLI Tools
=========

topobathykit includes a unified command-line utility — ``cache_manager`` — for
inspecting, verifying integrity, and purging cached data.  A separate ``run_server``
script starts the tile server.

Understanding the Cache Hierarchy
----------------------------------

topobathykit maintains five cache tiers, ordered from the safest to the most
expensive to rebuild:

.. list-table:: Cache Tier Inventory
   :widths: 5 25 40 30
   :header-rows: 1

   * - #
     - Tier
     - Paths (relative to ``~/.cache/topobathykit/``)
     - Rebuild cost
   * - 1
     - Output tiles & metadata
     - ``tiles/visual/``, ``tiles/data/``, ``tiles/raw/`` (PNGs, NPY/NPZ, ``_meta.json``, ``_src.npz``)
     - Seconds — re-rendered on next tile request
   * - 2
     - Fused zarr
     - ``fused_zarr/`` (multi-provider composite grids)
     - Minutes — re-fused from provider zarr
   * - 3
     - Provider zarr
     - ``{provider}/zarr/*.zarr`` (rasterised per-provider grids)
     - Minutes–hours — re-rasterised from raw source files
   * - 4
     - Discovery caches
     - 5 JSON/GeoJSON metadata files (see below)
     - Seconds–minutes — re-queried from disk or network
   * - 5
     - Raw source files ⚠️
     - ``*.bag``, ``*.tiff``, ``*.tif``, ``*.laz`` in provider directories
     - Hours — full re-download

**Tier 4 metadata & discovery caches** (lightweight indices, fast to rebuild):

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - File (relative to ``~/.cache/topobathykit/``)
     - Stores
   * - ``ncei_bag/discovery_cache.json``
     - bbox → BAG download-URL list (NCEI ArcGIS API)
   * - ``metadata/ncei_bag_redirects.json``
     - NCEI landing-page URL → ``.bag`` file URL
   * - ``noaa_topobathy/*.zip``
     - per-project tile-index shapefiles (one per lidar project)
   * - ``metadata/noaa_coastal_lidar.json``
     - project ID → folder name (S3 index HTML)
   * - ``metadata/noaa_project_extents.geojson``
     - project spatial bbox index (GeoJSON)

Discovery caches survive server restarts so tile generation is fully offline
once a region is hydrated.  Invalidate them when you expect newly published
survey data to be available.

**Archived upstream vintages** (never purged): upstream sources that restate
data keep every version they served, so a product can name and rebuild from the
versions it used (see ``vintage_set`` in the README).  Purges, ``--clean`` and
``/cache/clear`` skip these paths:

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Path (relative to ``~/.cache/topobathykit/``)
     - Stores
   * - ``noaa_bluetopo/schemes/``
     - every BlueTopo tile scheme downloaded (checked against NOAA S3 once a day)
   * - ``noaa_bluetopo/archive/<tile>/<vintage>/``
     - raw GeoTIFF and RAT of each tile vintage, SHA-256 checked, with ``vintage.json``
   * - ``noaa_bluetopo/zarr/<tile>@<vintage>_navd88_v3.zarr``
     - kept when no raw GeoTIFF of that vintage is archived (the only copy)
   * - ``vdatum.sqlite``
     - NOAA VDatum offsets per VDatum release (the API serves only the current one)
   * - ``vintage_sets/``
     - stored vintage sets, one JSON file per set ID

Pre-archive files (``noaa_bluetopo/BlueTopo_Tile_Scheme.gpkg``,
``tile_url_cache.json``, ``sidecars/``) are no longer used for new tiles; the
migration below reads them as evidence.

.. note::

   ``noaa_topobathy`` and ``usgs_3dep`` are *streaming providers*: they read
   Cloud Optimized GeoTIFFs directly from S3 and write straight to provider
   zarr.  ``noaa_bluetopo`` downloads each tile vintage once into its archive
   (above), which purges keep.  Only ``ncei_bag``, ``usgs_lidar``, and
   ``ncei_cudem`` populate tier 5.


Cache Manager
-------------

Use ``cache_manager`` for all cache operations: status, integrity checks, and
selective or bulk purging.

Interactive Mode (default)
^^^^^^^^^^^^^^^^^^^^^^^^^^

Run without arguments to enter the interactive menu:

.. code-block:: bash

   python -m topobathykit.scripts.cache_manager

The menu displays a live status table and loops after each operation::

   topobathykit Cache Manager
   ==========================
     Cache root : ~/.cache/topobathykit
     Total size : 4.2 GB

     #   Tier                            Size    Items
     ────────────────────────────────────────────────────────
   ✓  [1] Output tiles & metadata          23.4 MB      847
   ✓  [2] Fused zarr                        0.2 MB        3
   ✓  [3] Provider zarr                     3.8 GB       12
   ✓  [4] Discovery caches                 12.0 KB        5
   ✓  [5] Raw source files ⚠               0.4 GB       38

     ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
     [1–5] purge tier   [c] check integrity   [i] tier info   [q] quit

Available interactive commands:

- ``1``–``5`` — purge that tier (prompts for confirmation; tier 5 requires typing ``yes``)
- ``c`` — run a read-only integrity audit across all providers and discovery caches
- ``i`` — print detailed per-tier descriptions with when/why to purge
- ``q`` — quit

Non-Interactive Flags
^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   # 1. Integrity audit (read-only)
   python -m topobathykit.scripts.cache_manager --check

   # 2. Integrity check + delete corrupt files and stale locks
   python -m topobathykit.scripts.cache_manager --clean

   # 3. Purge a specific tier
   python -m topobathykit.scripts.cache_manager --purge 1

   # 4. Purge multiple tiers
   python -m topobathykit.scripts.cache_manager --purge 1 2 4

   # 5. Purge all tiers (prompts for tier 5 confirmation unless --yes)
   python -m topobathykit.scripts.cache_manager --purge all

   # 6. Dry run — preview what would be deleted without deleting
   python -m topobathykit.scripts.cache_manager --dry-run --purge all

   # 7. Skip confirmation prompts (use with care for tier 5)
   python -m topobathykit.scripts.cache_manager --yes --purge 1 2

Arguments
^^^^^^^^^

- ``--check`` — read-only integrity scan (corrupt files, stale locks, malformed JSON)
- ``--clean`` — same as ``--check`` but also deletes the corrupt/stale items
- ``--purge TIER [TIER ...]`` — tier number(s) 1–5, or ``all``
- ``--dry-run`` — show what would be deleted without deleting
- ``--yes`` — skip confirmation prompts
- ``--lock-timeout N`` — seconds before a ``.lock`` file is considered stale (default: 3600)
- ``--migrate-vintages`` — label a cache built before vintage tracking (preview; add
  ``--apply`` to change it).  Copies VDatum offsets under ``--vdatum-release`` (default
  ``4.8``), records that release in BAG and topobathy Zarrs, renames BlueTopo Zarrs to
  ``<tile>@<vintage>``, and moves fused cells to keys that name their vintages.  Run it
  with the service stopped and the cache backed up.


Common Scenarios
^^^^^^^^^^^^^^^^

**Re-render tiles after a style change**

.. code-block:: bash

   python -m topobathykit.scripts.cache_manager --purge 1 --yes

**Force re-fusion after updating the policy YAML**

.. code-block:: bash

   # Purge fused zarr so next tile request re-runs the fusion pipeline
   python -m topobathykit.scripts.cache_manager --purge 2 --yes

**NCEI has published new multibeam surveys for your area**

.. code-block:: bash

   python -m topobathykit.scripts.cache_manager --purge 4 --yes

**NOAA has re-issued BlueTopo tiles**

Nothing to do.  The provider checks NOAA for a new tile scheme once a day; a
re-issued tile becomes a new vintage on its next request and the old vintage
stays archived.  ``TOPOBATHY_BLUETOPO_SCHEME_REFRESH=0`` turns the check off.

**A new NOAA topobathy lidar project was added to the archive**

.. code-block:: bash

   python -m topobathykit.scripts.cache_manager --purge 4 --yes

**Start completely fresh (keep raw source files)**

.. code-block:: bash

   # Clears tiers 1–4; raw files are retained so re-rendering is fast
   python -m topobathykit.scripts.cache_manager --purge 1 2 3 4 --yes

**Check for corrupt or stale files after a crash**

.. code-block:: bash

   python -m topobathykit.scripts.cache_manager --check

   # If issues are found, run with --clean to delete them
   python -m topobathykit.scripts.cache_manager --clean

.. note::

   Purging a tier does **not** purge lower-numbered tiers.  For example, purging
   tier 4 (metadata & discovery caches) does not delete provider zarr or raw source files.
   If the underlying provider data is still cached, discovery caches will be
   re-populated from that local data on the next tile request — no network calls
   are needed for already-cached survey regions.


Server Management
-----------------

To run the tile server for local development or production usage:

.. code-block:: bash

   # Start the server on port 9595 with 8 worker processes
   micromamba run -n topobathykit python service/run_server.py --host 0.0.0.0 --port 9595 --workers 8

Arguments:
^^^^^^^^^^

- ``--host``: Bind address (default: 127.0.0.1)
- ``--port``: Port to listen on (default: 9595)
- ``--workers``: Number of worker processes (default: 4)
- ``--debug``: Enable debug logging (default: 0)
