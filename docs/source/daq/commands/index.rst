Commands
========

Overview
--------

This section documents all data acquisition and control commands available in the ``R`` class. All commands accept common keyword arguments for targeting |drone|\ s and customizing runtime behavior.

Targeting Drones with ``com_to``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default, all commands operate on all |drone|\ s specified in ``drone_list`` during ``R`` instantiation. To run a command on a subset of |drone|\ s, use the ``com_to`` argument:

.. code-block:: python

   # Target a single drone
   RC.take_vna_sweep(com_to="1.1")

   # Target multiple specific drones
   RC.take_vna_sweep(com_to=["1.1", "1.3"])

   # Target all drones on a board
   RC.take_vna_sweep(com_to="1")

**``com_to`` Specification:**

- String: ``"1.1"`` targets a single |drone|, ``"1"`` targets all |drone|\ s on board 1
- List of strings: ``["1.1", "1.2", "2.1"]`` targets multiple specific |drone|\ s
- ``None`` or omitted: Defaults to all |drone|\ s in ``drone_list``

Argument Conventions
^^^^^^^^^^^^^^^^^^^^

Many commands accept tone frequencies, powers, phases, and other parameters that can be specified in multiple ways:

**Scalar, List, or File Path:**

.. code-block:: python

   # Scalar: use same value for all drones
   RC.take_target_sweep(chan_bw=50.0)

   # List: one value per drone (order matches com_to or drone_list)
   RC.take_target_sweep(chan_bw=[50.0, 55.0, 50.0])

   # File path: load from .npy file
   RC.take_target_sweep(tone_freqs="/path/to/frequencies.npy")

   # Special string values: e.g., "gen" for auto-generate
   RC.take_target_sweep(tone_powers="gen")

**Nested Lists for Per-Tone Values:**

When specifying per-tone values across multiple |drone|\ s, use nested lists:

.. code-block:: python

   # Nested: list of lists (outer dimension = drones, inner dimension = tones)
   tone_freqs = [
       [4.0e9, 4.1e9, 4.2e9],  # Frequencies for drone 1.1
       [4.05e9, 4.15e9, 4.25e9]  # Frequencies for drone 1.2
   ]
   RC.take_target_sweep(tone_freqs=tone_freqs, com_to=["1.1", "1.2"])

Configuration Parameter Defaults
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Command parameters default to values stored in the drone configuration files:

.. code-block:: python

   # Uses chan_bw from drone_config.yaml
   RC.take_target_sweep()

   # Overrides chan_bw for this call
   RC.take_target_sweep(chan_bw=100.0)

Runtime arguments **always take priority** over configuration file values. See :doc:`../configs` for configuration file structure and default values.

Parallelism and Method Timing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Parallelism Control:**

The ``parallel_boards`` and ``parallel_drones`` settings in the system configuration control command parallelism:

- ``parallel_boards``: Number of boards to run in parallel. ``-1`` = all boards in parallel
- ``parallel_drones``: Number of |drone|\ s per board to run in parallel (1-4)

Some commands force specific parallelism due to hardware constraints:

- **Attenuation commands** (``set_atten``, ``get_atten``): Force ``parallel_drones=1`` due to shared serial interface
- See :ref:`daq_configs` for details

**Method Timing:**

Most ``R`` methods are decorated with ``@method_timer`` and ``@header`` decorators that log command start/stop times and duration. Enable detailed timing by setting file/terminal logging levels to ``TIMER`` or ``DEBUG``.

Return Values and Error Handling
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Return Value Patterns:**

- **Sweep commands** (``take_vna_sweep``, ``take_target_sweep``): Return list of file paths (one per |drone|)
- **Monitoring commands** (``get_atten``, ``get_temps``): Return list or tuple of values (one per |drone|)
- **Configuration commands** (``write_config_comb``): Return OCS reply objects from firmware
- **Detector finding** (``find_detectors``): Return tuple of (detector counts, file paths)

**Exceptions:**

Commands may raise exceptions if configuration files are invalid, network communication fails, or input parameters are out of range. Check log files for detailed error messages.

Available Commands
------------------

.. toctree::
   :maxdepth: 2
   :caption: Detailed Documentation:

   sweeps
   tod
   tuning
   calibration