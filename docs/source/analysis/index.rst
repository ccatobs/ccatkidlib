Analysis
========

The analysis library provides a unified interface for loading and analyzing |RFSoC| data products. It is built around a hierarchical class structure that separates data loading from analysis, enables lazy evaluation of large datasets, and supports both single-detector and array-level analyses through a composable architecture.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   classes/index
   working_with_large_data
   routines
   configs
   viz

Overview
--------

Philosophy and Design
^^^^^^^^^^^^^^^^^^^^^

The library follows several key principles:

**Lazy Loading and Caching**
  Data files are located during initialization but not loaded into memory. The underlying Polars DataFrames are loaded lazily via cached properties on first access, allowing you to construct analysis objects efficiently without immediately consuming large amounts of memory. This is particularly important for multi-detector analyses that may chain together multiple data products.

**Hierarchical Class Structure**
  The class hierarchy maps naturally onto the data hierarchy: a ``Detector`` combines a ``Timestream`` (time-ordered data), a ``Target`` sweep (detector-centric frequency sweep), and optionally a ``VNA`` sweep (full bandwidth sweep), each containing data for multiple physical |KID|\ s. A ``Network`` then aggregates multiple ``Detector`` objects (often from the same session at different times or conditions) to track how detector behavior evolves.

**DataFrame-Centric Storage**
  All data is stored in `*Polars* <https://www.pola-rs.org/>`_ DataFrames, enabling efficient vectorized operations, lazy query evaluation, and integration with the *Polars* ecosystem. Per-tone quantities follow a consistent naming convention (``{prefix}_{data_name}_{tone_number}``) allowing flexible transformation pipelines. Each ``Data`` object maintains two DataFrames: the main ``.data`` DataFrame contains full measurements (many rows per tone), while the ``.properties`` DataFrame aggregates scalar results (one row per tone) such as quality factors, resonance frequencies, and fit parameters. This separation enables efficient memory usage and supports both detailed per-measurement analysis and population-level detector characterization.

**Configuration-Driven Analysis**
  Behavior is driven by externalized YAML configuration files (*Jinja2*-templated) rather than hardcoded defaults. This includes column naming conventions, file paths, visualization settings, and logging levels. Each ``Data`` object carries its configuration, enabling reproducibility across analyses.

**Modular Transformations**
  Rather than mutating data in place, transformations (e.g., phase rotation, magnitude calculation, fitting) add new prefixed columns to DataFrames. This preserves provenance and enables multiple analysis branches from the same underlying data.

Data Structure Overview
^^^^^^^^^^^^^^^^^^^^^^^

The analysis library is organized around a hierarchy of complementary data classes, from simple frequency sweeps to composite multi-detector arrays.

The ``Data`` base class (``ccatkidlib.analysis.core.data``) provides universal attributes and methods for all |RFSoC| data products:

- **File location** — given a timestamp and data type, or a full path, locate the data file(s) and their associated configuration files
- **Data loading** — lazy loading of Polars DataFrames from ``.npy`` or ``.g3`` files
- **Transformation pipelines** — adding derived columns to the DataFrame
- **Properties** — extracting per-tone scalar results into a separate DataFrame

For detailed documentation on each class, refer to the :doc:`classes/index` page.

Sweep Data (``Sweep``, ``VNA``, ``Target``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Sweep data represents the detector response as a function of frequency. The ``Sweep`` base class (``ccatkidlib.analysis.core.sweep``) handles loading and plotting of frequency-domain data. Two subclasses address different measurement contexts:

- **``VNA``** — full 512 MHz bandwidth sweeps showing all tones and noise across the band. Used for array-level frequency planning and debugging.
- **``Target``** — sweeps centered on individual detector tones, capturing the resonance lineshape.

Timestream Data (``Timestream``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``Timestream`` class (``ccatkidlib.analysis.core.timestream``) handles time-ordered detector readout. Timestreams contain the in-phase (|I|) and quadrature (|Q|) components of the detector response as a function of time.

Composite Data (``Detector``, ``Network``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Higher-level analyses often require combining multiple data types for a single set of detectors:

- **``Detector``** — combines VNA, Target, and Timestream data files.
- **``Network``** — aggregates multiple ``Detector`` objects (often from the same session but at different times or measurement conditions) into a single Polars DataFrame, enabling tracking of detector behavior changes and population-level analysis.

Configuration and Utilities
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The analysis library uses two externalized YAML configuration files to control behavior. See the :doc:`configs` page for detailed documentation on configuration file format and conventions:

- **`` analysis_config.yaml ``** — specifies column naming conventions, file paths, logging levels, pickle/parquet settings, and fitting parameters
- **`` analysis_config.viz ``** (or similar) — specifies visualization defaults (colors, fonts, axis limits, etc.)

Visualization
^^^^^^^^^^^^^

The library provides interactive visualization tools built on `HoloViews <http://holoviews.org/>`_ and `Datashader <https://datashader.org/>`_. Each ``Data`` class exposes methods for plotting its contents in context-appropriate ways:

- Sweep classes plot resonance curves with optional model overlays
- Timestream classes plot time traces and power spectral densities with interactive downsampling
- Detector and Network classes provide summary plots for array-level diagnostics

See the :doc:`viz` page for detailed examples.

For techniques and best practices for processing large datasets efficiently, see the :doc:`working_with_large_data` page.

Getting Started
^^^^^^^^^^^^^^^

A typical analysis workflow:

1. **Locate data** — instantiate a ``Data`` class (e.g., ``Target``, ``Timestream``) with the drone ID, timestamp, and data type. The object locates the files and their configs without loading.

2. **Access data** — reference the `` .data `` property to trigger lazy loading. Polars expressions enable efficient column filtering and transformations.

3. **Transform** — apply domain-specific routines (rotation, fitting, properties extraction) to add new columns to the DataFrame.

4. **Analyze** — query the resulting DataFrame or extract properties for statistical analysis.

5. **Visualize** — use the `` .plot_* `` methods to generate interactive plots for publication or debugging.

For higher-level analyses combining multiple data types, instantiate a ``Detector`` or ``Network`` object instead, which handles the complexity of coordinating multiple data sources.

.. seealso::
   - :doc:`../daq/index` — for |RFSoC| data acquisition and measurement control
   - :doc:`../api/ccatkidlib.analysis` — for complete API documentation