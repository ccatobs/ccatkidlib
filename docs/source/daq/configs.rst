.. _daq_configs:

Configuration Files
===================

**ccatkidlib** uses multiple configuration files to control |RFSoC| boards and store operational state. All configuration files are YAML with Jinja2 templating support, allowing for parameterized configuration values.

.. important::

   Configuration parameters marked with ``*`` are measurement-specific and should be customized per measurement. Parameters marked with ``?`` are system-specific and should be set once for your hardware setup. Parameters marked with ``-`` are internal and should not be edited.

Loading Configuration Files
----------------------------

Configuration files are automatically loaded when instantiating an ``R`` control object. Use the ``load_config()`` function to manually load YAML configuration files with Jinja2 template rendering:

.. autofunction:: ccatkidlib.io.load_config
   :noindex:

Editing Configurations at Runtime
----------------------------------

Configuration files can be edited programmatically during a measurement using the ``io.edit_config()`` function. This is the recommended approach for modifying parameters after an ``R`` control object has been instantiated.

.. autofunction:: ccatkidlib.io.edit_config
   :noindex:

**Example:**

.. code-block:: python

   from ccatkidlib import io

   # Update a simple parameter
   io.edit_config(RC.io_cfg, 'name', 'new_measurement_name')

   # Update nested parameters using list notation
   io.edit_config(RC.drone_cfg[0], ['tones', 'chan_bw'], 1.0)

   # Add a new parameter with append=True
   io.edit_config(RC.ext_cfg, ['boards', 'b1', 'custom_field'], 'value', append=True)

This function:
- Updates configuration dictionaries in-memory
- Supports nested keys via list notation (e.g., ``['tones', 'NCLO']``)
- Can append new keys with ``append=True``
- Provides error handling for invalid keys

System Configuration File
--------------------------

The system configuration is a two-document YAML file (separated by ``---``) containing an *external* configuration and an *IO* configuration. Both documents are rendered as Jinja2 templates before parsing. The file path is determined by the ``CCATKIDLIB_SYSTEM_CONFIG`` environment variable, or defaults to ``system_config.yaml`` in the *ccatkidlib/rfsoc* directory.

External Configuration Document
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The external configuration document tracks per-board monitoring state and measurement metadata that persist across the same session. It is automatically updated by calls to ``get_stats()`` and can also be manually edited to record operational state that changes during a measurement.

**Example:**

.. code-block:: yaml

   sess_id: null

   boards:
     b1:
       avail_space: null
       ps_temp: null
       pl_temp: null

**Parameters:**

- ``sess_id``: Session identifier for the measurement (links to IO configuration)
- ``boards``: Per-board monitoring state updated during measurements

  - ``avail_space``: Available disk space on the board (in GB), updated by ``get_stats()``
  - ``ps_temp``: Power supply temperature (in °C), updated by ``get_stats()``
  - ``pl_temp``: Programmable logic temperature (in °C), updated by ``get_stats()``

.. note::

   The external configuration persists for the duration of a measurement session (same ``sess_id``). It tracks quantities that change over time, such as temperatures and available disk space. Users can manually add fields to track additional state relevant to their measurement workflow.

IO Configuration Document
^^^^^^^^^^^^^^^^^^^^^^^^^^

The IO configuration document is the primary configuration file edited by users. It specifies which |drone|\ s are available, board network addresses, parallelism settings, OCS agent details, data storage paths, logging configuration, and timestream backend options.

**Jinja2 Variables:**

Before the actual configuration, define reusable Jinja2 variables:

.. code-block:: text

   {% set measurement_name="CCAT_Measurement_2026" %}
   {% set root_dir="/data/ccatkidlib" %}
   {% set g3_root_dir="/data/g3_files" %}
   {% set drone_dir="/path/to/drone_configs" %}

Measurement Identification
"""""""""""""""""""""""""""

Configure basic measurement metadata:

.. code-block:: yaml

   sess_id: null
   name: "{{measurement_name}}"        # * Measurement name
   desc: "Description of measurement"  # * Measurement description

- ``sess_id``: Unique session identifier (internal use, leave as ``null``)
- ``name``: Measurement name (measurement-specific, used in file naming)
- ``desc``: Measurement description for logging and documentation

Drone and Board Configuration
"""""""""""""""""""""""""""""

Specify which |drone|\ s to control and board initialization behavior:

.. code-block:: yaml

   drone_list: ['1', '2.1']  # * List of boards/drones to use

   init:
     initialize_boards: True   # * Whether to re-initialize boards
     initialize_drones: True   # * Whether to run drone initialize commands
     restart: False            # * Whether to restart already running drones

   runtime:
     parallel_boards: -1  # * Number of boards in parallel (-1 for all)
     parallel_drones: 4   # * Number of drones in parallel (1-4)

- ``drone_list``: List of boards and |drone|\ s to control. Can specify entire boards (e.g., ``'1'``) or individual |drone|\ s (e.g., ``'2.1'``)
- ``init.initialize_boards``: Whether to reinitialize |RFSoC| boards on startup
- ``init.initialize_drones``: Whether to initialize drones (sets attenuators, NCLOs, etc.)
- ``init.restart``: Whether to restart already-running drones
- ``runtime.parallel_boards``: Number of boards to run in parallel. Set to ``-1`` to parallelize all boards, or a positive integer to limit parallelism
- ``runtime.parallel_drones``: Number of |drone|\ s to run in parallel (1-4). Note: Attenuation commands (``set_atten``, ``get_atten``) force this to 1 due to shared serial interface

.. note::

   |Drone| IDs follow the ``bid.drid`` naming convention, where ``bid`` is the |RFSoC| board ID and ``drid`` is the |drone| number (1-4). Board-only specifications (e.g., ``'1'``) automatically expand to all |drone|\ s on that board.

Board Configuration
"""""""""""""""""""

Configure per-board hardware parameters and network addresses:

.. code-block:: yaml

   boards:
     b1:
       name: rfsoc99              # ? RFSoC name (CCAT naming convention)
       board_ip: '192.168.2.99'   # ? Board IP address
       sampling_freq: 488.28      # - Timestream sampling frequency (Hz)
       max_power: 32767           # - Max power at drone DACs
       drone_cfg: "{{drone_dir}}/drone_config.yaml"  # * Path to drone config file

- ``boards.<board_id>.name``: Name of the |RFSoC| (for logging, not used functionally)
- ``boards.<board_id>.board_ip``: IP address for communicating with the |RFSoC| board
- ``boards.<board_id>.sampling_freq``: Sampling frequency for timestream data (in Hz). Can be modified but implementation is not yet available
- ``boards.<board_id>.max_power``: Maximum DAC power level (internal use)
- ``boards.<board_id>.drone_cfg``: Path to the drone configuration YAML file for this board

Timestream Configuration
""""""""""""""""""""""""

Configure timestream data collection and storage:

.. code-block:: yaml

   timestream:
     udp_ip: "192.168.3.40"  # ? Control computer UDP IP for packet capture
     udp_port: 4096          # ? Control computer UDP port
     g3: True                # * Whether to save .g3 files (requires rfsoc-streamer)
     mv_g3: True             # * Whether to move .g3 files to ccatkidlib data tree
     file_rotation_time: 600 # * Length of .npy timestream files (seconds)
     save_interval: 3        # * Buffer save interval for .npy timestreams (seconds)

- ``timestream.udp_ip``: IP address on the control computer for receiving UDP timestream packets
- ``timestream.udp_port``: UDP port for timestream packet reception
- ``timestream.g3``: Whether to save timestreams as ``.g3`` files (requires *rfsoc-streamer*)
- ``timestream.mv_g3``: Whether to move ``.g3`` files into the *ccatkidlib* data directory
- ``timestream.file_rotation_time``: Duration of each ``.npy`` timestream file (in seconds)
- ``timestream.save_interval``: Interval between buffer flushes for ``.npy`` timestreams (in seconds)

.. seealso::

   For more information on timestream output file formats, see :doc:`save`.

OCS Agent Configuration
"""""""""""""""""""""""

Configure OCS agent details for |RFSoC| control:

.. code-block:: yaml

   pcs_agents:
     rfsoc_agent: "det-queenagent"  # ? RFSoC agent ID

- ``pcs_agents.rfsoc_agent``: OCS agent ID for the |RFSoC| control agent

File IO Configuration
"""""""""""""""""""""

Configure file paths, naming, and logging:

.. code-block:: yaml

   file_paths:
     root_dir: "{{root_dir}}"                      # * Root data directory
     g3_root_dir: "{{g3_root_dir}}"                # * Root .g3 file directory
     data_dir: "{{root_dir}}/{{measurement_name}}" # * Data directory for this measurement
     g3_dir: "{{g3_root_dir}}/g3/g3"               # ? Directory for .g3 files (from rfsoc-streamer)

     primecam_readout: "/home/rfsoc/primecam_readout/src/"         # ? primecam_readout source code directory
     master_drone_list: "/home/rfsoc/primecam_readout/master_drone_list.yaml" # ? Master drone list file
     pcs_dir: "/home/rfsoc/ocs-site-configs/"       # ? OCS directory with default.yaml
     ssh_key: "/home/rfsoc/.ssh/id_ecdsa"           # ? Path to private SSH key
     drone_dir: "/home/xilinx/primecam_readout/drones" # - Drone directory on board

   save_file_names:
     timestream: '{{measurement_name}}_tstream' # * Timestream file name prefix
     targ_sweep: '{{measurement_name}}_targ'    # * Target sweep file name prefix
     vna_sweep: '{{measurement_name}}_vna'      # * VNA sweep file name prefix

   board_file_names:
     vna:
       s21: 's21_vna'
       res: 'f_res_vna'
       comb_freq: 'freqs_vna'
       comb_amp: 'amps_vna'
       comb_phi: 'phis_vna'
     targ:
       s21: 's21_targ'
       res: 'f_res_targ'
       comb_freq: 'f_rf_tones_comb'
       comb_amp: 'a_tones_comb'
       comb_phi: 'p_tones_comb'

- ``file_paths.root_dir``: Root directory for *ccatkidlib* data files
- ``file_paths.g3_root_dir``: Root directory for *rfsoc-streamer* ``.g3`` files
- ``file_paths.data_dir``: Directory for this measurement's data
- ``file_paths.save_file_names``: Prefixes for saved data files
- ``file_paths.board_file_names``: File names on the |RFSoC| boards for data storage

Automatic Disk Cleanup
""""""""""""""""""""""

Configure automatic disk space management:

.. code-block:: yaml

   clean:
     threshold: 10       # * Remaining disk space threshold (GB)
     olderThanDaysAgo: 1 # * Delete files older than this many days
     ftype: '.npy'       # * File type to clean
     tmp: True           # * Whether to clean temporary directories

- ``clean.threshold``: Trigger automatic cleanup when remaining disk space falls below this threshold (GB). Use negative number to disable
- ``clean.olderThanDaysAgo``: Delete files older than this number of days
- ``clean.ftype``: File type to clean (e.g., ``.npy``)
- ``clean.tmp``: Whether to clean temporary directories on control computer and boards

Logging Configuration
"""""""""""""""""""""

Configure logging behavior:

.. code-block:: yaml

   io:
     file_level: 'DEBUG'                            # * File logging level
     terminal_level: 'INFO'                         # * Terminal logging level
     logging_fname: "ccatkidlib_{{measurement_name}}.log" # * Log file name
     max_size: 100                                  # * Max log file size (MB)
     influx_output: True                            # * Whether to push stats to InfluxDB
     save_data: True                                # * Whether to save data files
     save_config_copy: True                         # * Whether to save config copy

- ``io.file_level``: Logging level for file output. Options: ``PCS``, ``DEBUG``, ``TIMER``, ``INFO``, ``HEADER``, ``WARNING``, ``ERROR``, ``CRITICAL``
- ``io.terminal_level``: Logging level for terminal output. Same options as file_level
- ``io.logging_fname``: Name of the master log file
- ``io.max_size``: Maximum size of log file before rotation (MB)
- ``io.influx_output``: Whether to push measurement info to InfluxDB
- ``io.save_data``: Whether to save data files (set ``False`` for testing)
- ``io.save_config_copy``: Whether to save copies of configuration files (recommended ``True``)

Drone Configuration File
------------------------

Each |drone| has its own configuration document stored in a multi-document YAML file (one document per |drone| per board, up to 4 |drone|\ s). These files are automatically updated in-place by DAQ methods after each operation.

**File Format:** A single drone configuration file contains up to 4 YAML documents, one for each |drone| on a board (e.g., ``1.1``, ``1.2``, ``1.3``, ``1.4``).

**Example Structure:**

.. code-block:: yaml

   ---
   # Document 1: Drone 1.1
   com_to: '1.1'
   ...
   ---
   # Document 2: Drone 1.2
   com_to: '1.2'
   ...

Drone Identification
^^^^^^^^^^^^^^^^^^^^

Configure basic |drone| parameters:

.. code-block:: yaml

   com_to: '1.1'                 # ? bid.drid (Board ID & Drone ID)
   udp_source_ip: '192.168.3.50' # ? UDP IP address for timestreaming
   udp_source_port: 4096         # ? UDP port

- ``com_to``: |Drone| identifier in ``bid.drid`` format (read-only)
- ``udp_source_ip``: IP address of the |drone| for UDP timestream packets
- ``udp_source_port``: UDP port for timestream packets

Tone Configuration
^^^^^^^^^^^^^^^^^^

Configure frequency |tone|\ s and power parameters:

.. code-block:: yaml

   tones:
     NCLO: 257                # * Numerically controlled local oscillator (MHz)
     full_bandwidth: 512      # - Full bandwidth of sweeps (MHz, fixed)
     chan_bw: 0.5             # * Target sweep bandwidth per tone (MHz)
     sweep_steps: 500         # * Number of frequency points per tone sweep
     num_tones: null          # - Number of |tone|\ s in current comb
     tone_freqs: null         # - Frequencies of |tone|\ s in current comb (Hz)
     tone_powers: null        # - Powers of |tone|\ s in current comb
     tone_phis: null          # - Phases of |tone|\ s in current comb (radians)
     noise_tones: []          # * Indices of noise |tone|\ s in comb

     custom:
       tone_freqs: []         # * Custom |tone| frequencies (Hz)
       tone_powers: []        # * Custom |tone| powers
       tone_phis: []          # * Custom |tone| phases (radians)
       generation:
         gen_attempts: 5      # * Phase generation attempts (minimize crest factor)
         rescale_power: False # * Whether to rescale if power exceeds DAC limit

     noise:
       tone_freqs: []         # * Noise |tone| frequencies (Hz)
       tone_powers: []        # * Noise |tone| powers
       tone_phis: []          # * Noise |tone| phases (radians)

- ``NCLO``: Numerically controlled local oscillator frequency (MHz)
- ``chan_bw``: Bandwidth around each |tone| for target sweeps (MHz)
- ``sweep_steps``: Number of frequency points sampled in each target sweep
- ``tone_freqs``, ``tone_powers``, ``tone_phis``: Current |tone| comb (automatically updated)
- ``noise_tones``: Indices of noise |tone|\ s (not used for readout)
- ``custom.*``: Custom |tone| parameters, can be a scalar, list, or path to ``.npy`` file
- ``noise.*``: Noise |tone| parameters for future expansion

Attenuation Configuration
^^^^^^^^^^^^^^^^^^^^^^^^^

Configure RF drive and sense attenuators:

.. code-block:: yaml

   atten:
     drive: 15  # * Drive (DAC) attenuation in dB (0-31.75)
     sense: 15  # * Sense (ADC) attenuation in dB (0-31.75)

- ``atten.drive``: Drive attenuation (DAC path), in dB (range 0-31.75)
- ``atten.sense``: Sense attenuation (ADC path), in dB (range 0-31.75)

Detector Configuration
^^^^^^^^^^^^^^^^^^^^^^

Configure |KID| detector metadata:

.. code-block:: yaml

   det_config:
     network: "loopback"              # * Detector array network name
     detector_type: "loopback"        # * Detector material
     nominal_num_detectors: 0         # * Expected number of detectors
     nominal_detector_freqs: []       # * Expected detector resonance frequencies

     found_num_detectors: null        # * Number of detectors found
     found_detector_freqs: null       # * Found detector frequencies
     found_detector_freqs_filtered: null # * Filtered detector frequencies

- ``network``: Detector array network name (for logging, following CCAT naming convention)
- ``detector_type``: Material/type of detectors (for logging)
- ``nominal_num_detectors``: Expected number of detectors (for logging)
- ``nominal_detector_freqs``: Expected resonance frequencies (for reference)
- ``found_*``: Automatically populated by ``find_detectors()`` and updated by ``tune_tone_placement()``

Detector Finding Parameters
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Configure peak detection algorithm for automatic |KID| identification:

.. code-block:: yaml

   det_find:
     peak_prom_std: 2         # * Peak prominence in noise standard deviations
     peak_prom_db: 0          # * Peak prominence in dB
     peak_dis: 50             # * Minimum distance between peaks (frequency bins)
     width_min: 5             # * Minimum resonance width (bins)
     width_max: 800           # * Maximum resonance width (bins)
     stitch: True             # * Whether to stitch resonances across VNA sweeps
     stitch_sw: 100           # * Stitch window (bins)
     continuum_wn: 300        # * Continuum window for background subtraction (bins)
     remove_cont: True        # * Whether to remove continuum
     remove_noise: True       # * Whether to remove noise |tone|\ s
     noise_wn: 30000          # * Noise window (bins)
     phase_filter: True       # * Whether to filter by phase response
     filter_wn: 3             # * Phase filter window (bins)

These parameters control the ``findVnaResonators`` algorithm from *primecam_readout*:

- ``peak_prom_std``, ``peak_prom_db``: Peak detection sensitivity (higher = more selective)
- ``peak_dis``: Minimum separation between detected peaks
- ``width_min``, ``width_max``: Resonance width constraints
- ``stitch``: Whether to combine resonances across adjacent VNA sweeps
- ``remove_cont``, ``remove_noise``: Background and noise filtering
- ``phase_filter``: Whether to validate using phase response

Tone Placement Tuning Parameters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Configure tuning methods for optimal |tone| placement on resonances:

.. code-block:: yaml

   tune_placement:
     method: 'min'  # * Tuning method: 'min' or 'grad'
     grad:
       trim:
         window: 2             # * Number of FWHMs around minimum
         savgol_window: 9      # * Savitzky-Golay filter window (use 1 for no filtering)
         savgol_order: 1       # * Savitzky-Golay polynomial order
       diff:
         savgol_window: 21     # * SG filter window for derivative
         savgol_order: 1       # * SG polynomial order for derivative

- ``method``: Tuning algorithm (``'min'`` = place at resonance minimum, ``'grad'`` = place at maximum phase gradient)
- ``grad.trim.window``: Number of full-width half-maxima (FWHMs) to retain around resonance
- ``grad.trim.savgol_window``: Smoothing window for resonance width estimation
- ``grad.diff.savgol_window``: Smoothing window for phase gradient calculation

Additional Parameters
^^^^^^^^^^^^^^^^^^^^^

.. code-block:: yaml

   ADC_RMS: null  # * RMS power measured at the ADC (populated during measurements)

- ``ADC_RMS``: RMS power level at the ADC (automatically updated during measurements)
