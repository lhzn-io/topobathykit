Fusion Policy DSL
=================

topobathykit logic is defined in **Fusion Policy** files (YAML). A policy describes *what* data to fetch and *how* to combine it to create a variable (e.g., elevation).

Structure
---------

A policy file consists of metadata and a list of variables (layers) to generate.

.. code-block:: yaml

    name: "Western Long Island Sound Fusion"
    version: "1.1.0"
    crs: "EPSG:3857"  # Output Coordinate Reference System

    variables:
      - name: "elevation"
        description: "Topobathymetry (Meters)"
        steps:
          # List of composition steps (Bottom-Up order)
          - provider: "gebco"
            product: "sub_ice_topo_bathymetry"
            operation: "overwrite"

          - provider: "usgs_3dep"
            product: "1m"
            operation: "overwrite"

Variables
---------

Currently, the runtime supports generating a single variable: ``elevation``. Future versions may support uncertainty or source masks.

Composition Steps
-----------------

The ``steps`` list defines the fusion order. Steps are processed sequentially. Later steps are applied *on top of* previous steps using the specified **Operator**.

Fields
~~~~~~

- **provider**: The registered provider alias (e.g., ``gebco``, ``usgs_3dep``, ``ncei_bag``).
- **operation**: The blending operation to apply: ``overwrite`` or ``metric_feather`` (the default). ``metric_feather`` without a ``blend_distance`` behaves as ``overwrite``.
- **blend_distance**: (Optional) Feathering distance in meters for ``metric_feather``.
- **product**: (Optional) Informational label for the provider product. It is not passed to the provider.
- **description**: (Optional) Human-readable note.
- **filter**: (Optional) FilterConfig options mapping to provider-specific arguments (e.g. ``include_patterns``, ``exclude_patterns``, ``max_interpolation_gap_m``).
- **transitions**: (Optional) A list of rules for smoothing edges based on what lies beneath.

Unknown keys in a step, a transition rule or a variable are rejected when the
policy is loaded, so a misspelled field fails loudly instead of falling back to
a default. The step key ``operator`` is still accepted as a deprecated alias of
``operation`` and emits a ``FutureWarning``. Transition rules are the exception:
their key is ``operator`` (see below).

Advanced Provider Filtering (FilterConfig)
------------------------------------------

Providers can accept arbitrary metadata or filtering instructions via the ``filter`` block. This is especially useful for excluding specific interpolations or natively smoothing sub-scale gaps before the data ever reaches the fusion compiler.

.. code-block:: yaml

    - provider: "noaa_bluetopo"
      operation: "metric_feather"
      filter:
        exclude_patterns: ["*.interpolated", "*Chart*"]
        max_interpolation_gap_m: 15.0

- **include_patterns** / **exclude_patterns**: A list of strings (supporting ``fnmatch`` wildcards like ``*``) to whitelist or blacklist specific survey IDs or URLs (e.g. omitting historical or interpolated data from BlueTopo or BAGs). For ``usgs_3dep`` the patterns match the STAC asset file name (e.g. ``USGS_13_n41w074.tif``), the same names ``/analyze`` reports. A glob must match the whole name, so a pattern for text in the middle of a name needs ``*`` on both sides. BlueTopo contributor names look like ``H11445_MB_VR_MLLW.interpolated``, ``GMRT_61m_US3MA1AD`` and ``US,US,graph,Chart 12300_20030301_US3MA1AC_20260417``: ``*.interpolated`` and ``*Chart*`` match them, ``Chart*`` does not. A pattern that starts with ``(?i)`` or ``^`` is a regular expression matched from the start of the name.
- **keep_gmrt_derived**: ``noaa_bluetopo`` only. On the outer shelf BlueTopo carries NOAA's resampled copy of GMRT, in contributors named ``GMRT_*``. When the policy also has a ``gmrt`` step, these contributors are skipped by default so GMRT is not fused twice (the skip is logged at INFO). Set ``keep_gmrt_derived: true`` to keep them. Kept or not, they are marked ``derived_from: gmrt`` in the provenance.
- **max_interpolation_gap_m**: Float distance in meters. Any internal `NaN` gap (data holiday) smaller than this physical distance will be natively interpolated via distance-transform morphology by the provider before it is merged. This heals "screen-door" artifacts without blurring the actual survey boundaries.
- **exclude_tid** / **include_tid**: ``gebco_2025`` only; give one, not both. A list of GEBCO type identifier (TID) codes: cells whose TID is in ``exclude_tid``, or not in ``include_tid``, are dropped. The codes are those GEBCO 2025 publishes (table below); any other value fails validation. Added in 0.3.0.
- **drop_plateaus**: any provider. Drops small flat patches whose level is far from that of the cells around them, such as the constant blocks some gridded products leave where a fill was pasted into surveyed terrain. A patch is a 4-connected group of cells whose neighbors differ by at most ``tolerance_m`` and whose values span at most twice that. It is dropped when it has ``min_cells`` to ``max_cells`` cells and its median differs by more than ``min_offset_m`` from the median of the one-cell ring around it (at least 4 finite ring cells). Added in 0.3.0.

  .. code-block:: yaml

      - provider: "gebco_2025"
        operation: "overwrite"
        filter:
          exclude_tid: [70]          # pre-generated grids
          drop_plateaus:
            min_offset_m: 50         # required
            min_cells: 4             # default 4
            max_cells: 400           # default 400; larger flats are terrain (shelf, plains)
            tolerance_m: 1.0         # default 1.0

  ``drop_plateaus`` runs on the provider's native grid, before alignment to the canvas, because resampling smears a flat patch into its surroundings. Over the 12.3 million cells of 614 cached GEBCO 2025 tiles (northeastern United States and a few test areas), ``min_offset_m: 50`` with the other defaults dropped 8 cells, all on land: a lake 80 m below its rim and a flat summit 71 m above its ring. Lakes and flat summits are real, so on a step that also covers land, check what the filter drops (the step outcome counts it as ``plateaus_masked``, and the log names the cell).

Both filters set dropped cells to NaN, so the cell is treated like any other cell without data: earlier policy steps show through it under ``overwrite`` and transition rules, and ``metric_feather`` blends the step in from the edge of the hole. Where no earlier step has data, the cell stays NaN, apart from the one- and two-pixel gap fill applied to every fused cell. At 15 arc-seconds a dropped GEBCO cell is about 460 m across, so give such areas a layer beneath (or above) that covers them. Step outcomes report the counts as ``tid_masked`` and ``plateaus_masked``.

A policy that uses neither option keeps its cache key from before 0.3.0: options left unset are omitted from the policy content that the key hashes.

.. list-table:: GEBCO 2025 type identifier (TID) codes
   :header-rows: 1
   :widths: 10 90

   * - TID
     - Source
   * - 0
     - Land
   * - 10-17
     - Direct measurement: 10 singlebeam, 11 multibeam, 12 seismic, 13 isolated sounding, 14 ENC sounding, 15 lidar, 16 optical light sensor, 17 combination of direct methods
   * - 40-46
     - Indirect: 40 predicted from satellite gravity, 41 interpolated by computer algorithm, 42 contours from charts, 43 contours from ENCs, 44 bathymetric sounding, 45 predicted from flight-derived gravity, 46 grounded iceberg draft
   * - 70-72
     - Unknown: 70 pre-generated grid, 71 unknown source, 72 steering points

Operators
---------

overwrite
~~~~~~~~~
Hard replacement. Where the new layer has data (valid), it replaces the underlying value.

.. code-block:: yaml

    operation: "overwrite"

metric_feather
~~~~~~~~~~~~~~
Smooths the transition between the new layer and the base layer over a specified distance.

.. code-block:: yaml

    operation: "metric_feather"
    blend_distance: 100.0  # Meters

Topologies (Transition Rules)
-----------------------------

For advanced fusion, you can specify **Transition Rules** to apply different operators depending on *which* provider supplied the current value of a pixel in the base layer. The runtime tracks this per pixel by provider, independent of the finer per-survey ids written to ``source_elevation``.

*Example*: Feather into GEBCO (Bathymetry), but Hard-Cut against USGS Lidar (Land).

.. code-block:: yaml

    - provider: "noaa_bluetopo"
      operation: "overwrite"  # Applied where no transition rule matches
      transitions:
        - target_provider: "gebco_2025"
          operator: "metric_feather"
          blend_distance: 500.0


Runtime Policy Override
-----------------------

Policies are normally loaded from a YAML file at server startup, but both the
``/fuse`` and ``/hydrate`` endpoints accept a ``policy_yaml`` field that lets
you pass raw YAML at request time. This is useful for:

- **Testing a policy change** before committing it to the server.
- **One-off fusion** with a region-specific provider stack.
- **Hydrating a cache** for a custom policy without restarting the server.

Custom policies produce **separate cache entries** (keyed by a SHA256 hash of
the policy content), so they never collide with the server default or with each
other.

See :doc:`fuse_endpoint` and :doc:`hydration` for API details and examples.
