Quickstart Example
==================

Overview
--------

An instance of the ``R`` class is the main entry point for controlling one or more |RFSoC| boards. This page provides practical examples and step-by-step guidance for common DAQ workflows.

For a complete reference of all DAQ methods and their parameters, see the :doc:`commands/index` page.

Configuration Setup
^^^^^^^^^^^^^^^^^^^

To instantiate an ``R`` control object, the path to a ``system`` configuration file can be provided through one of the following methods (in priority order):

1. Via the ``cfg_path`` argument
2. Via a ``CCATKIDLIB_SYSTEM_CONFIG`` environment variable

If neither option is provided, *ccatkidlib* will attempt to locate a ``system_config.yaml`` file in ``ccatkidlib/rfsoc``. If a valid ``system`` configuration file cannot be found or if it is incorrectly formatted, a ``FileNotFoundError`` or ``ValueError`` will be raised respectively.

An example configuration file (``example_system_config.yaml``) can be found in ``ccatkidlib/rfsoc``. For an in-depth overview of the ``system`` and other configuration files, see the :ref:`daq_configs` page.

The ``R`` control object can be initialized as follows:

.. code-block:: python

    from ccatkidlib.rfsoc import R

    # Initialize the R control object
    # The system configuration file path can be provided explicitly
    # or through the CCATKIDLIB_SYSTEM_CONFIG environment variable
    RC = R(cfg_path="path/to/system_config.yaml")

    # List all available drones
    print(f"Available drones: {RC.drone_list}")

.. _running_commands:

Running Commands
^^^^^^^^^^^^^^^^

Once an ``R`` control object is instantiated, DAQ methods can be called to send commands to the |RFSoC| board(s). By default, commands are sent to all |RFSoC| |drone|\ s specified in the ``system`` configuration file. For all methods, a subset of drones can instead be specified using the ``com_to`` argument. Each |drone| is identified according to the **primecam_readout** naming convention of ``bid.drid``, where ``bid`` is the |RFSoC| board number and ``drid`` is the |RFSoC| drone number (1-4).

**Configuration Parameters:** Many DAQ methods accept optional parameters to customize their behavior (e.g., ``sweep_steps``, ``chan_bw``, ``peak_prom_db``). These parameters can be provided in two ways:

1. In ``drone_config.yaml`` files (default values per drone)
2. As runtime arguments to the method call

When both are provided, **runtime arguments take priority** over configuration file values. This allows you to set defaults in configuration files while still being able to override them on a per-call basis.

Command Overview
^^^^^^^^^^^^^^^^

The main **ccatkidlib** DAQ operations are:

1. **Frequency Sweeps** — :math:`S_{21}` vs. readout frequency sweeps for characterizing RF response
2. **Timestreams** — Time-ordered :math:`S_{21}` data streams (TODs) for detector readout

Additionally, *ccatkidlib* provides calibration methods (e.g., ``set_atten``) and higher-level routines specific to |KID| detector identification and tuning. See the :doc:`commands/index` page for a full list of available DAQ commands.

Output Files
^^^^^^^^^^^^

All DAQ operations automatically save data files, configuration files, and comb files to the data directory specified in the IO configuration. Data files are timestamped to enable correlation with metadata. Sweep data is stored in subdirectories (``vna/``, ``targ/``), timestream data in ``timestream/``, and configuration artifacts in ``config/``.

For complete details on file structure, formats, and locations, see the :doc:`save` page.

General DAQ Operations
----------------------

These operations are applicable to any RF system controlled via the |RFSoC| board.

Attenuation Control
^^^^^^^^^^^^^^^^^^^

Adjust the drive (DAC) and sense (ADC) attenuation levels:

.. note::

    Attenuation control requires an |RFSoC| enclosure with frontend attenuators installed on both the drive (digital-to-analog converter, DAC) and sense (analog-to-digital converter, ADC) signal paths. The control computer must have *PySerial* installed on the RFSoC board(s) to communicate with the digitally controlled attenuators via serial connection.

.. code-block:: python

    # Set attenuation levels
    RC.set_atten(drive=5.0, sense=15.0)  # drive and sense in dB (0-31.75)

    # Check current attenuation settings
    drive_attens, sense_attens = RC.get_atten()
    print(f"Drive attenuations: {drive_attens} dB")
    print(f"Sense attenuations: {sense_attens} dB")

Taking a VNA Sweep
^^^^^^^^^^^^^^^^^^

Perform a VNA sweep across the full 512 MHz available bandwidth. By default, the sweep uses 1,000 equally-spaced |tone|\ s across the entire frequency range and collects complex transmission (:math:`S_{21}`) data at each frequency point.

.. code-block:: python

    # Take a VNA sweep on all drones
    RC.take_vna_sweep()

    # Alternatively, sweep only specific drones
    RC.take_vna_sweep(
        com_to="1.1",  # board 1, drone 1
    )

    # Customize sweep parameters (e.g., number of sweep steps per tone)
    RC.take_vna_sweep(
        sweep_steps=200,  # number of steps each tone takes during sweep
        write_comb=True,  # whether to write a new VNA comb (default: True)
    )

See the :doc:`commands/index` page for detailed parameter documentation.

Taking a Targeted Sweep
^^^^^^^^^^^^^^^^^^^^^^^

Perform a sweep over a specified comb of |tone|\ s, sweeping each |tone| over a narrow bandwidth. This is useful for fine characterization of known resonances. The sweep collects complex transmission (:math:`S_{21}`) data for each |tone| while varying its frequency within the specified bandwidth.

.. code-block:: python

    # Take a target sweep with custom tone frequencies and powers
    RC.take_target_sweep(
        tone_freqs=[4.0e9, 4.1e9, 4.2e9],  # tone frequencies in Hz
        tone_powers="gen",  # use generated powers
    )

    # Customize sweep parameters
    RC.take_target_sweep(
        chan_bw=50.0,  # bandwidth around each tone in MHz
        sweep_steps=150,  # number of steps for each tone
        write_comb=True,  # write a new target comb (default: True if tone params specified)
    )

.. note::

   Target sweep parameters can be specified in ``drone_config.yaml`` files and overridden with runtime arguments (see :ref:`running_commands` section above).

Acquiring Time-Ordered Data (Timestreams)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Continuously stream complex transmission (:math:`S_{21}`) data for each |tone| over a specified time interval. The streamer captures UDP packets and can optionally save data as ``.g3`` files using the *rfsoc-streamer* software, or as ``.npy`` files in the *ccatkidlib* data tree.

.. code-block:: python

    # Acquire timestream data for 1 second
    RC.take_timestream(
        t_sec=1.0,  # acquisition duration in seconds
    )

    # Stream data to a g3 file (requires *rfsoc-streamer*)
    RC.take_timestream(
        t_sec=1.0,
        g3=True,  # save as g3 file (default: False)
        save_data=True,  # save to ccatkidlib data directory (default: from config)
        tone_freqs=[4.0e9, 4.1e9, 4.2e9],  # tone frequencies in Hz
    )

.. note::

   Using *rfsoc-streamer* is recommended when streaming with large numbers of |drone|\ s. For more information, see the :doc:`save` page on output file formats.


KID-Specific DAQ Operations
---------------------------

These operations are specific to characterizing and tuning |KID| detectors.

Detector Identification
^^^^^^^^^^^^^^^^^^^^^^^

Automatically identify |KID| resonators in the frequency band using peak detection on VNA sweep data. The detector finding process uses the lower-level *primecam_readout* ``findVnaResonators`` function and returns the frequencies of detected resonators, which are automatically written to a target sweep comb for subsequent tuning.

.. code-block:: python

    # Find detectors using an automated VNA sweep and peak detection
    num_detectors, vna_files = RC.find_detectors()
    print(f"Found detectors: {num_detectors}")

    # Use custom peak detection parameters
    RC.find_detectors(
        new_sweep=True,  # take a new VNA sweep (default: True)
        peak_prom_db=20.0,  # peak prominence in dB (larger = higher threshold)
        peak_prom_std=3.0,  # peak prominence in noise standard deviations
        peak_dis=10,  # minimum distance between peaks
        phase_filter=True,  # filter by phase response (default: from config)
    )

    # Only use existing sweep without taking a new one
    RC.find_detectors(new_sweep=False)

.. seealso::

   For detailed descriptions of all peak detection parameters, see the method documentation in :doc:`commands/index`.

Tone Placement Tuning
^^^^^^^^^^^^^^^^^^^^^

Refine the positioning of |tone|\ s on detected resonators using target sweep data. This method automatically locates the frequency corresponding to minimum transmission (the resonance) for each |tone|, which provides optimal sensitivity for detector readout. Two placement methods are available:

- ``method='min'`` — Place |tone| at the frequency with minimum :math:`|S_{21}|` (resonance minima)
- ``method='grad'`` — Place |tone| at the frequency with largest gradient in the |KID| phase

.. code-block:: python

    # Tune tone placement by locating minima in target sweeps
    target_files = RC.tune_tone_placement()

    # Customize sweep parameters during tuning
    RC.tune_tone_placement(
        chan_bw=50.0,  # bandwidth around each tone in MHz
        sweep_steps=150,  # number of steps for each tone
        new_sweep=True,  # take a new target sweep (default: True)
    )

    # Use existing tone positions without taking a new sweep
    RC.tune_tone_placement(new_sweep=False)

.. note::

   Additional placement methods may be added as needed for specific tuning strategies. See the method documentation for the latest available options.
