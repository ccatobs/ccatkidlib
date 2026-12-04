Frequency Sweeps
================

Frequency sweeps measure complex transmission (:math:`S_{21}`) data across a range of frequencies. The two sweep types serve different purposes: broadband VNA sweeps for discovery and narrowband target sweeps for characterization.

VNA Sweeps
----------

A VNA (Vector Network Analyzer) sweep covers the full 512 MHz readout bandwidth uniformly using equally-spaced |tone|\ s. VNA sweeps are typically used for initial |KID| detector finding and system characterization across the entire available frequency range.

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.take_vna_sweep
   :noindex:

**Common Parameters:**

- ``sweep_steps`` (int, optional): Number of frequency points per |tone| during the sweep. Default from drone config.
- ``write_comb`` (bool, optional): Whether to write a new VNA comb file. Default: ``True``
- ``com_to`` (str | list[str], optional): Target |drone|\ s. Default: all |drone|\ s in ``drone_list``

**Example:**

.. code-block:: python

   # Basic VNA sweep on all drones
   vna_files = RC.take_vna_sweep()

   # Custom sweep with more points per tone
   vna_files = RC.take_vna_sweep(sweep_steps=500, com_to="1.1")

**Returns:**

List of paths to saved VNA sweep files (one per |drone|)

**See Also:**

For complete output file information, see :doc:`../save`

Target Sweeps
-------------

A target sweep performs a narrower frequency sweep centered on the |tone| frequencies currently loaded on the |drone|'s comb. Each |tone| is swept over a bandwidth controlled by the ``chan_bw`` parameter. Target sweeps are used for iterative tuning and monitoring detector response in targeted regions of interest.

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.take_target_sweep
   :noindex:

**Common Parameters:**

- ``tone_freqs`` (float | list[float] | str, optional): Custom |tone| frequencies (Hz). Can be a scalar, list, or path to ``.npy`` file
- ``tone_powers`` (str | float | list[float], optional): Custom |tone| powers. Options: ``"gen"`` (auto-generate), scalar, list, or ``.npy`` file path
- ``chan_bw`` (float, optional): Bandwidth around each |tone| in MHz. Default from drone config
- ``sweep_steps`` (int, optional): Number of frequency points per |tone|. Default from drone config
- ``write_comb`` (bool, optional): Whether to write a new target comb file. Default: ``True`` if tone params specified
- ``com_to`` (str | list[str], optional): Target |drone|\ s. Default: all |drone|\ s

**Example:**

.. code-block:: python

   # Target sweep using existing comb
   targ_files = RC.take_target_sweep()

   # Custom target sweep with specific frequencies
   targ_files = RC.take_target_sweep(
       tone_freqs=[4.0e9, 4.1e9, 4.2e9],
       tone_powers="gen",
       chan_bw=50.0,  # 50 MHz bandwidth around each tone
       sweep_steps=200
   )

   # Sweep only specific drones
   targ_files = RC.take_target_sweep(com_to=["1.1", "1.2"])

**Returns:**

List of paths to saved target sweep files (one per |drone|)

**See Also:**

For complete output file information, see :doc:`../save`

Configuration and Comb Files
-----------------------------

Manage configuration and frequency combs:

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.write_config_comb
   :noindex:

**Common Parameters:**

- ``com_to`` (str | list[str], optional): Target |drone|\ s. Default: all |drone|\ s

**Purpose:**

Explicitly write the current |tone| comb and configuration files. This is called automatically by sweep methods, but can be used to save a specific comb state at any time.
