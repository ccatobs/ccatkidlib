Working With Large Data
=======================

The analysis library is designed to efficiently process large detector datasets. This page documents the key patterns and techniques for working with large data, including selective analysis, caching, parallelism, and persistent storage.

Column Prefixes
---------------

Analysis methods add new computed columns to the DataFrame rather than modifying existing ones. Computed columns follow the naming convention ``{prefix}_{data_name}_{tone_number_zero_padded}`` (e.g., ``rot_I_0007``, ``mag_0007``). The ``prefix`` parameter allows multiple versions of the same computation to coexist in the DataFrame. For example, you might compute both ``I`` and ``rot_I`` (rotated |I|) for the same tone. The ``prefix`` parameter can be:

- A string (e.g., ``prefix="rot"``) to apply a single prefix
- A list of strings (e.g., ``prefix=["rot", "norm"]``) to run the analysis on multiple prefixes at once, creating columns for each
- ``""`` (default, empty string) for no prefix

When using a list of prefixes, method-specific parameters can also be specified as lists to apply different values per prefix. For example, ``IQ_rotate(prefix=["rot1", "rot2"], angle=[0, π/2])`` rotates by different angles for each prefix. See individual method docstrings for which parameters support per-prefix specification.

The ``return_prefix`` configuration option controls whether analysis methods return just the DataFrame or a tuple of ``(DataFrame, prefix_string)``.

Include/Exclude
---------------

Most analysis methods accept ``include`` and ``exclude`` parameters to selectively analyze a subset of tones or detectors. ``include`` specifies which items to analyze; ``exclude`` specifies which to skip. If both are ``None``, all items are analyzed. This reduces memory usage and computation time when analyzing specific detectors or tones:

.. code-block:: python

    # Analyze only tones 10-20
    targ.phase_fit(include=list(range(10, 21)))

    # Analyze all tones except problematic ones
    stream.psd(exclude=[5, 12, 18])

Recalculation and Caching
-------------------------

Results are cached by default because they are stored as columns in the DataFrame. When a transformation method runs, it adds new prefixed columns to ``.data``. On subsequent calls, the method checks if those columns already exist and reuses them rather than recomputing. Set ``recalc=True`` to force recalculation and overwrite existing columns. Set ``recalc=False`` (default) to reuse cached results. This is particularly useful when working with intermediate steps:

.. code-block:: python

    # First run: computes and adds columns to .data
    det.cable_delay()

    # Subsequent runs: reuses existing columns
    det.IQ_unwind()  # Uses previously computed cable_delay columns
    det.IQ_norm()    # Uses previously computed cable_delay columns

    # Force recomputation if needed
    det.cable_delay(recalc=True)  # Recomputes and overwrites columns

Multiprocessing
---------------

Computationally intensive routines support parallelism via the ``ex`` (executor) and ``max_workers`` parameters. For efficient multiprocessing across multiple method calls, create a single ``ProcessPoolExecutor`` once and pass it to all methods, specifying ``max_workers`` to control batch size:

.. code-block:: python

    from concurrent.futures import ProcessPoolExecutor

    # Create one executor to reuse across multiple methods
    # max_workers determines batch size even when ex is provided
    with ProcessPoolExecutor(max_workers=8) as ex:
        targ.phase_fit(ex=ex, max_workers=8)
        targ.linewidth_fit(ex=ex, max_workers=8)
        stream.psd(ex=ex, max_workers=8)

The ``max_workers`` parameter controls the batch size for processing. If ``ex`` is ``None``, a new executor is created with ``max_workers`` worker processes. If an ``ex`` executor is provided, it will be used for execution and ``max_workers`` still determines how work is batched.

Pickling Analysis Objects
--------------------------

All analysis classes (``Data``, ``Detector``, ``Network``) are picklable, allowing you to save and restore analysis state. When pickled, cached DataFrame attributes are automatically saved to ``.parquet`` files for efficiency rather than storing them in memory. This enables:

- Saving intermediate analysis results to disk
- Resuming analysis from a saved checkpoint
- Efficient storage of large cached DataFrames

Pickle/parquet settings are controlled via the ``analysis_config.yaml`` configuration file. When an object is unpickled, the parquet files are automatically reloaded into memory on first access via the cached property mechanism.

.. seealso::
   - :doc:`classes/index` — Data classes for loading and analyzing RFSoC data
   - :doc:`configs` — Configuration file reference
