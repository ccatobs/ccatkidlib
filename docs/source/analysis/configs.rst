Configuration Files
===================

The analysis library uses externalized YAML configuration files (with *Jinja2* templating support) to control analysis behavior and naming conventions. Configuration files are automatically located and loaded when a ``Data`` object is instantiated and attached to it, enabling reproducible and customizable analysis pipelines.

.. important::

   Configuration parameters marked with ``*`` are measurement-specific and should be customized per analysis workflow. Parameters marked with ``?`` are system-specific and should be set once for your environment. Parameters marked with ``-`` are internal and should not be edited.

Analysis Configuration File
---------------------------

The `` analysis_config.yaml `` file is a two-document YAML file (separated by ``---``) containing analysis settings and visualization defaults. The file is Jinja2-templated, allowing parameterized paths and settings.

Tone Configuration
^^^^^^^^^^^^^^^^^^^

Configure tone-related parameters:

.. code-block:: yaml

   tones:
     max_tones: 1000  # Maximum number of tones per data file

- ``max_tones``: Maximum expected number of tones in a comb. This determines how many digits are used for zero-padding tone numbers in column naming (e.g., 1000 means 4 digits: ``I_0001``, ``I_0002``, etc.). The general principle of the convention system is to establish consistent, predictable naming patterns so that downstream code can reliably construct column names without hardcoding them.

File Paths
^^^^^^^^^^

Specify where data files and fitting code are located:

.. code-block:: yaml

   file_paths:
     root_data_dir: '/mnt/ext/cooldown_202510'    # * Root directory of processed data
     g3_root_dir: '/mnt/ext/'                      # * Root directory of g3 timestream data
     fit_dir: '/home/dp649/fitting/'               # ? Directory containing fitting code
     original_root_data_dir: '/mnt/md0/'           # ? Original root directory for older data
     original_g3_root_dir: '/mnt/md0/'             # ? Original g3 root directory for older data

- ``root_data_dir``: Root directory where analysis data files are stored
- ``g3_root_dir``: Root directory where g3 timestream files are stored
- ``fit_dir``: Directory containing external detector fitting code
- ``original_root_data_dir``, ``original_g3_root_dir``: Used for data taken before migration (for backward compatibility)

Logging Configuration
^^^^^^^^^^^^^^^^^^^^^

Configure logging behavior per class:

.. code-block:: yaml

   io:
     file_logging:
       network_level: 'INFO'      # * File logging level for Network objects
       detector_level: 'INFO'      # * File logging level for Detector objects
       data_level: 'CRITICAL'      # * File logging level for Data objects
       logging_root_dir: '/mnt/ext/cooldown_202510'  # * Root directory for log files
       logging_fname: 'analysis.log'                 # * Log file name
       max_size: 100               # * Max log file size before rotation (MB)
     terminal_logging:
       network_level: 'INFO'      # * Terminal logging level for Network objects
       detector_level: 'INFO'      # * Terminal logging level for Detector objects
       data_level: 'CRITICAL'      # * Terminal logging level for Data objects

- ``file_logging.*_level``: Logging level for file output (per-class configuration allows fine-grained control)
- ``terminal_logging.*_level``: Logging level for terminal output
- ``logging_fname``: Name of the master log file
- ``max_size``: Maximum log file size before rotation (MB)

Pickle/Parquet Settings
^^^^^^^^^^^^^^^^^^^^^^^

Configure how ``Data`` objects are serialized when pickled:

.. code-block:: yaml

   io:
     pickle:
       pickle_root_dir: '/mnt/ext/cooldown_202510'  # * Root directory for pickle files
       curr_pickle_root_dir: '/mnt/ext/cooldown_202510'  # ? Current pickle root (if moved)
       pickle_dataframes: False    # * Whether to pickle DataFrames or save as parquet
       overwrite: False            # * Whether to overwrite existing pickle/parquet files

- ``pickle_root_dir``: Directory where pickle files are saved
- ``pickle_dataframes``: When ``False`` (recommended), cached DataFrames are saved as separate ``.parquet`` files for efficiency. When ``True``, DataFrames are stored in the pickle file
- ``overwrite``: Whether to overwrite existing files

Naming Conventions
^^^^^^^^^^^^^^^^^^

The `` convention `` section establishes consistent naming schemes for column names and analysis output. The general principle is to enable code to reliably construct column names without hardcoding them, supporting flexible transformation pipelines and column filtering.

**Data Names** — standard column identifiers:

.. code-block:: yaml

   convention:
     name:
       in_phase: 'I'               # In-phase component
       quadrature: 'Q'             # Quadrature component
       magnitude: 'mag'            # Magnitude
       phase: 'phase'              # Phase
       frequency: 'f'              # Frequency

**Property Names** — scalar results extracted from data:

.. code-block:: yaml

       tone_frequency: 'tone_freq'           # Tone frequency
       total_quality_factor: 'Q'             # Quality factor
       internal_quality_factor: 'Q_i'        # Internal Q
       coupling_quality_factor: 'Q_c'        # Coupling Q
       resonant_frequency: 'f_0'             # Resonance frequency

**Prefix Names** — transformations applied to generate new columns:

.. code-block:: yaml

     prefix:
       rotate: 'rotate'            # IQ rotation
       scale: 'scale'              # Scaling
       trim: 'trim'                # Trimming
       normalize: 'norm'           # Normalization
       complex_fit: 'complex_fit'  # Complex fitting results
       phase_fit: 'phase_fit'      # Phase fitting results

These prefixes are used to construct column names when transformations are applied (e.g., ``rotate_I_0001``, ``norm_Q_0002``).

Visualization Configuration
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The second document in `` analysis_config.yaml `` contains visualization defaults:

.. code-block:: yaml

   static_plot:
     sweep:
       aspect: 1                # Aspect ratio
       fig_size: 100            # Figure size
       marker: 'o'              # Marker style
       marker_size: 3           # Marker size
     stream:
       aspect: 1
       fig_size: 100
       datashade: True          # Whether to use datashader for large datasets

   save:
     save_fig: True             # * Whether to auto-save figures
     overwrite: False           # * Whether to overwrite existing figures
     fig_root_dir: '/mnt/ext/cooldown_202510'  # * Directory for saved figures
     fig_fmt: 'png'             # * Figure format (png, jpeg, html, svg)
     figs_per_file: 144         # * Maximum figures per output file

- These settings control default styling and behavior for all plotting methods across the library

.. seealso::

   - :doc:`working_with_large_data` — General principles of configuration-driven analysis
   - :doc:`../daq/configs` — System configuration for |RFSoC| data acquisition