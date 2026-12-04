Detector Finding & Tuning
=========================

This section covers automated detector identification and optimization workflows for |KID| detector arrays.

Detector Finding
----------------

Automatic detector identification uses a peak-finding workflow: a VNA sweep is performed, peaks are identified using prominence-based thresholding, an optional phase response filter can be applied, and the resulting |tone| frequencies are written to the |drone| configuration for subsequent tuning.

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.find_detectors
   :noindex:

**Common Parameters:**

- ``new_sweep`` (bool): Whether to take a new VNA sweep. Default: ``True``
- ``com_to`` (str | list[str]): Target |drone|\ s. Default: all |drone|\ s

**Peak Detection Parameters** (override ``det_find`` config):

- ``peak_prom_std`` (float | list[float]): Peak prominence in noise standard deviations (larger = more selective)
- ``peak_prom_db`` (float | list[float]): Peak prominence in dB (larger = more selective)
- ``peak_dis`` (int | list[int]): Minimum distance between peaks in frequency bins
- ``width_min`` (int | list[int]): Minimum resonance width in bins
- ``width_max`` (int | list[int]): Maximum resonance width in bins

**Advanced Options:**

- ``sweep_steps`` (int): Points per |tone| in VNA sweep
- ``stitch`` (bool): Whether to combine resonances across VNA sweep boundaries
- ``remove_cont`` (bool): Whether to subtract continuum background
- ``remove_noise`` (bool): Whether to remove noise |tone|\ s
- ``phase_filter`` (bool): Whether to filter by phase response
- ``write_targ_comb`` (bool): Whether to write found frequencies as target comb. Default: ``True``

**Example:**

.. code-block:: python

   # Basic detector finding with new VNA sweep
   num_detectors, vna_files = RC.find_detectors()

   # Custom detection parameters
   num_detectors, vna_files = RC.find_detectors(
       new_sweep=True,
       peak_prom_db=15.0,  # 15 dB prominence threshold
       peak_dis=50,        # 50-bin minimum separation
       phase_filter=True,
       com_to="1.1"
   )

   # Use existing VNA sweep without new measurement
   num_detectors, vna_files = RC.find_detectors(new_sweep=False)

**Returns:**

Tuple of:
- List of number of detectors found (one per |drone|)
- List of VNA file paths used for detection (one per |drone|)

**Side Effects:**

- Updates ``det_config.found_num_detectors``, ``found_detector_freqs``, and ``found_detector_freqs_filtered`` in drone configuration
- Writes new target comb file with found detector frequencies
- Saves detection metadata and results

Tone Frequency Tuning
---------------------

Tone frequency tuning optimizes the placement of readout |tone|\ s on detected resonances. Two methods are available, selectable per-|drone| via the ``tune_placement.method`` parameter in the drone configuration file.

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.tune_tone_placement
   :noindex:

**Common Parameters:**

- ``new_sweep`` (bool): Whether to take a new target sweep. Default: ``True``
- ``com_to`` (str | list[str]): Target |drone|\ s. Default: all |drone|\ s

**Sweep Parameters** (override drone config):

- ``tone_freqs`` (float | list[float] | str): Custom |tone| frequencies (Hz)
- ``chan_bw`` (float | list[float]): Bandwidth around each |tone| in MHz
- ``sweep_steps`` (int | list[int]): Number of points per |tone| in target sweep

**Example:**

.. code-block:: python

   # Basic tuning with new target sweep
   targ_files = RC.tune_tone_placement()

   # Custom sweep parameters during tuning
   targ_files = RC.tune_tone_placement(
       new_sweep=True,
       chan_bw=50.0,     # 50 MHz bandwidth per tone
       sweep_steps=200,
       com_to=["1.1", "1.2"]
   )

   # Use existing sweep without new measurement
   targ_files = RC.tune_tone_placement(new_sweep=False)

**Returns:**

List of target sweep file paths used for tuning (one per |drone|)

**Side Effects:**

- Updates ``det_config.found_detector_freqs`` with tuned frequencies
- May update ``tones.tone_freqs``, ``tone_powers``, and ``tone_phis`` depending on method

Tuning Methods
^^^^^^^^^^^^^^

``'min'`` Method (Default)
""""""""""""""""""""""""""

The ``'min'`` method places each |tone| at the frequency with minimum :math:`|S_{21}|`, corresponding to the resonance dip in transmission. This method delegates frequency optimization to the ``primecam_readout`` software stack's built-in minimizer and is fast and robust.

**Configuration:**

Set ``tune_placement.method: 'min'`` in drone config (the default).

``'grad'`` Method
"""""""""""""""""

The ``'grad'`` method places each |tone| at the frequency with the largest phase gradient. This gradient-based approach uses a *ccatkidlib*-native IQ-distance gradient calculation with Savitzky-Golay smoothing for frequency optimization, allowing finer control over placement.

**Configuration:**

Set ``tune_placement.method: 'grad'`` in drone config.

**Advanced Parameters:**

- ``tune_placement.grad.trim.window``: Number of full-width half-maxima (FWHMs) to retain around resonance
- ``tune_placement.grad.trim.savgol_window``: Savitzky-Golay window for resonance width estimation
- ``tune_placement.grad.trim.savgol_order``: Polynomial order for SG filter on magnitude data
- ``tune_placement.grad.diff.savgol_window``: SG window for phase gradient calculation
- ``tune_placement.grad.diff.savgol_order``: Polynomial order for SG filter on phase data

Tone Power Tuning
-----------------

Tone power tuning is not yet implemented.

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.tune_tone_power
   :noindex:

**Status:**

This method is a stub and currently returns ``None``. It is reserved for future implementation of automated power optimization routines.

Calibration Commands
--------------------

Additional calibration and monitoring commands:

**Set NCLO (Local Oscillator)**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.set_NCLO
   :noindex:

**Set Attenuation**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.set_atten
   :noindex:

**Get Attenuation**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.get_atten
   :noindex:

.. important::

   Attenuation commands run serially (``parallel_drones=1``) due to shared serial hardware interface. See :ref:`daq_configs` for details.

**Get Board Statistics**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.get_stats
   :noindex:

**Get ADC RMS Power**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.get_ADC_rms
   :noindex:

**Get Available Disk Space**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.get_avail_space
   :noindex:

**Get Board Temperatures**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.get_temps
   :noindex:
