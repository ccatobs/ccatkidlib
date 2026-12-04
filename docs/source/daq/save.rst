Output Files
============

All data acquisition and configuration state is automatically saved to a structured directory tree. This section describes the file organization, formats, and content of saved files.

Directory Structure
-------------------

Data is organized hierarchically by root directory, measurement name, date, session, and data type:

.. code-block:: text

   {{measurement_name}}/
   └── {{date}}/                        # Format: yyyy/mm/dd
       └── {{sess_id}}/
           ├── config/                  # Configuration and metadata
           │   ├── combs/               # Frequency comb files
           │   ├── res/                 # Detector finding results
           │   ├── {{measurement}}_config_ext_{{timestamp}}.yaml
           │   ├── {{measurement}}_config_io_{{timestamp}}.yaml
           │   └── B{{bid}}D{{drid}}_config_{{timestamp}}.yaml
           ├── vna/                     # VNA sweep data
           │   └── B{{bid}}D{{drid}}/
           │       └── {{measurement}}_vna_{{timestamp}}.npy
           ├── targ/                    # Target sweep data
           │   └── B{{bid}}D{{drid}}/
           │       └── {{measurement}}_targ_{{timestamp}}.npy
           ├── timestream/              # Timestream data (native backend)
           │   └── B{{bid}}D{{drid}}/
           │       └── {{measurement}}_tstream_{{timestamp}}.npy
           └── ccatkidlib_{{measurement_name}}.log

**Path Variables:**

- ``root_dir``: Root data directory (mount point, configured in system config)
- ``{{measurement_name}}``: Measurement name from system configuration (prefix for all files)
- ``{{date}}``: Date in ``yyyy/mm/dd`` format when R object instantiated
- ``{{sess_id}}``: Unix timestamp when R object instantiated (unique per R session)
- ``{{timestamp}}``: Unix timestamp when data was acquired (used for file pairing)
- ``B{{bid}}D{{drid}}``: Board and |drone| identifier (e.g., ``B1D1``, ``B2D3``)

**Example Complete Path:**

.. code-block:: text

   /data/ccatkidlib/CCAT_Measurement_2026/2026/12/04/1701619200/vna/B1D1/CCAT_Measurement_2026_vna_1701619234.npy

.. note::

   Files are timestamped to enable the analysis library to automatically pair data files with their associated combs and configuration files. When using the *rfsoc-streamer* backend, timestream data (``.g3`` files) is saved to a separate tree (``file_paths.g3_dir``) and can be optionally moved into the main data tree via ``timestream.mv_g3``.

Data Files
----------

Science data files contain frequency response measurements from DAQ operations.

VNA Sweeps
^^^^^^^^^^

**File Format:** ``.npy`` (NumPy binary)

**Content:** Complex transmission (:math:`S_{21}`) data sampled uniformly across the full 512 MHz readout bandwidth.

**Filename:** ``{{measurement}}_vna_{{timestamp}}.npy``

**Location:** ``vna/B{{bid}}D{{drid}}/``

**Data Structure:**

- Shape: ``(n_tones, n_steps)`` where ``n_tones`` = number of |tone|\ s, ``n_steps`` = sweep steps per |tone|
- Dtype: ``complex64`` (32-bit complex numbers)
- One file per |drone|

**Comb Files:** Associated comb files (``_freq_comb_{{timestamp}}.npy``, ``_amp_comb_{{timestamp}}.npy``, ``_phi_comb_{{timestamp}}.npy``) contain the frequencies, powers, and phases used for this sweep.

**Analysis:** The analysis library automatically loads and pairs VNA files with their associated combs and configuration files via the timestamping scheme.

Target Sweeps
^^^^^^^^^^^^^

**File Format:** ``.npy`` (NumPy binary)

**Content:** Complex transmission (:math:`S_{21}`) data sampled around specific |tone| frequencies (the loaded comb) over narrower bandwidths.

**Filename:** ``{{measurement}}_targ_{{timestamp}}.npy``

**Location:** ``targ/B{{bid}}D{{drid}}/``

**Data Structure:**

- Shape: ``(n_tones, n_steps)`` where ``n_tones`` = number of |tone|\ s in comb, ``n_steps`` = sweep steps per |tone|
- Dtype: ``complex64`` (32-bit complex numbers)
- One file per |drone|

**Comb Files:** Associated comb files (``_freq_comb_{{timestamp}}.npy``, ``_amp_comb_{{timestamp}}.npy``, ``_phi_comb_{{timestamp}}.npy``) contain the frequencies, powers, and phases for this sweep.

**Usage:** Target sweeps are used for iterative tuning and characterization. Each sweep produces a data file with its own timestamp for tracking tuning iterations.

Timestreams
^^^^^^^^^^^

Time-ordered data (TOD) streams are the primary science data product. Two backends produce different output formats.

**Native Backend (.npy)**

**File Format:** ``.npy`` (NumPy binary)

**Content:** Time-ordered complex transmission (:math:`S_{21}`) data at the board sampling rate (~488 Hz).

**Filename:** ``{{measurement}}_tstream_{{timestamp}}.npy``

**Location:** ``timestream/B{{bid}}D{{drid}}/``

**Data Structure:**

- Shape: ``(n_samples,)`` where ``n_samples`` = sampling_rate × acquisition_time
- Dtype: ``complex64`` (32-bit complex numbers)
- One file per |drone|

**File Rotation:** Large timestreams are split into files based on ``timestream.file_rotation_time`` (default: 600 seconds).

**rfsoc-streamer Backend (.g3)**

**File Format:** ``.g3`` (frame-based format from SPT-3G/CMB-S4 collaborations)

**Content:** Time-ordered complex transmission (:math:`S_{21}`) data with full metadata for all |tone|\ s.

**Filename:** Configured by *rfsoc-streamer* (typically ``r##d#_<timestamp>_<sequence>.g3``)

**Location:** ``file_paths.g3_dir`` (directory where *rfsoc-streamer* writes files)

**Organization:** Files can be moved to the main data tree via ``timestream.mv_g3: True``, or file paths can be stored in ``.txt`` files if ``mv_g3: False``

**Advantages:** Native multi-|drone| data support, full metadata integration, standardized g3 format from SPT-3G/CMB-S4 collaboration.

**Requirements:** *rfsoc-streamer* package must be installed on the control computer and configured for the |RFSoC| board.

Configuration and Metadata Files
---------------------------------

Configuration files and metadata are automatically saved for every measurement to enable reproducibility and data analysis.

Configuration Files
^^^^^^^^^^^^^^^^^^^

**System Configuration Files:**

- ``{{measurement}}_config_ext_{{timestamp}}.yaml`` — External configuration (board monitoring state)
- ``{{measurement}}_config_io_{{timestamp}}.yaml`` — IO configuration (operational parameters)

**Drone Configuration Files:**

- ``B{{bid}}D{{drid}}_config_{{timestamp}}.yaml`` — Per-|drone| state (frequencies, powers, phases, attenuations, detector info)

**Location:** ``config/``

**Content:** Timestamped snapshots of configuration state. Used by the analysis library to reconstruct measurement conditions and understand |drone| state at the time of each data acquisition. Saved after each DAQ operation (sweeps, timestream, finding, tuning).

**Format:** YAML with original Jinja2 variables rendered to concrete values.

Frequency Combs
^^^^^^^^^^^^^^^

**Files:** Three separate files per sweep type (VNA or target):

- ``{{name}}_freq_comb_{{timestamp}}.npy`` — |Tone| frequencies in Hz
- ``{{name}}_amp_comb_{{timestamp}}.npy`` — |Tone| amplitudes/powers in DAC units
- ``{{name}}_phi_comb_{{timestamp}}.npy`` — |Tone| phases in radians

**Location:** ``config/combs/``

**Usage:** Automatically loaded by the analysis library to interpret and pair with sweep data files using matching timestamps.

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.write_config_comb
   :noindex:

**Note:** Comb files are automatically written by ``take_vna_sweep()``, ``take_target_sweep()``, and explicitly via ``write_config_comb()``.

Detector Finding Results
^^^^^^^^^^^^^^^^^^^^^^^^^

**Files:**

- ``{{measurement}}_res_{{timestamp}}.json`` — Detector finding results

**Location:** ``config/res/``

**Content:** JSON/YAML file containing:

- Detected resonator frequencies (Hz)
- Peak metadata (prominence, width, quality factors)
- Peak detection parameters used
- Filtering information (number of peaks retained after filtering)

**Format:** Human-readable JSON or YAML depending on configuration.

**Updated By:** ``find_detectors()`` and ``tune_tone_placement()`` automatically save results with timestamps.

Logging
-------

Log Files
^^^^^^^^^

**File:** ``{{measurement}}_ccatkidlib.log``

**Location:** Root of ``{{sess_id}}/`` directory

**Content:** Complete log of all DAQ operations, including:

- Timestamps and durations of each command
- Configuration parameters and runtime arguments
- Status messages and warnings
- Error messages and stack traces
- Performance metrics (timing information at ``TIMER`` log level)

**Verbosity:** Controlled by ``io.file_level`` and ``io.terminal_level`` in system configuration.

**Log Levels:** Options include ``PCS`` (most verbose), ``DEBUG``, ``TIMER``, ``INFO`` (default), ``HEADER``, ``WARNING``, ``ERROR``, ``CRITICAL``.

