Calibration & Monitoring
=========================

This section covers calibration commands and board monitoring functions that are applicable to any |RFSoC| system configuration.

Attenuation Control
-------------------

Adjust RF drive and sense attenuators to control signal levels:

**Set Attenuation**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.set_atten
   :noindex:

**Common Parameters:**

- ``drive`` (float): Drive (DAC) attenuation in dB (range: 0-31.75)
- ``sense`` (float): Sense (ADC) attenuation in dB (range: 0-31.75)
- ``com_to`` (str | list[str]): Target |drone|\ s. Default: all |drone|\ s

**Example:**

.. code-block:: python

   # Set attenuation on all drones
   RC.set_atten(drive=10.0, sense=15.0)

   # Set on specific drone
   RC.set_atten(drive=5.0, sense=20.0, com_to="1.1")

.. important::

   Attenuation commands run serially (``parallel_drones=1``) due to the shared serial hardware interface connecting all attenuators on a board. Plan accordingly for time-sensitive applications.

**Get Attenuation**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.get_atten
   :noindex:

**Example:**

.. code-block:: python

   drive_attens, sense_attens = RC.get_atten()
   print(f"Drive attenuations: {drive_attens}")
   print(f"Sense attenuations: {sense_attens}")

**Returns:**

Tuple of (drive attenuations, sense attenuations) for all |drone|\ s

Local Oscillator Control
------------------------

**Set NCLO (Numerically Controlled Local Oscillator)**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.set_NCLO
   :noindex:

**Common Parameters:**

- ``NCLO`` (int | list[int]): NCLO frequency in MHz. Typical range: 150-350 MHz
- ``com_to`` (str | list[str]): Target |drone|\ s. Default: all |drone|\ s

**Example:**

.. code-block:: python

   # Set NCLO on all drones
   RC.set_NCLO(NCLO=257)

   # Set different NCLO values per drone
   RC.set_NCLO(NCLO=[257, 260, 257, 260], com_to=["1.1", "1.2", "1.3", "1.4"])

**Returns:**

List of NCLO values set on each |drone|

Board Monitoring
----------------

Monitor board performance and health:

**Get Board Statistics**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.get_stats
   :noindex:

**Purpose:**

Retrieve and cache board monitoring statistics. This updates the external configuration document with current board state including disk space and temperatures.

**Common Parameters:**

- ``com_to`` (str | list[str]): Target |drone|\ s. Default: all |drone|\ s

**Example:**

.. code-block:: python

   # Update board statistics
   RC.get_stats()

**Get ADC RMS Power**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.get_ADC_rms
   :noindex:

**Common Parameters:**

- ``com_to`` (str | list[str]): Target |drone|\ s. Default: all |drone|\ s

**Example:**

.. code-block:: python

   adc_rms = RC.get_ADC_rms()
   print(f"ADC RMS power: {adc_rms} dBm")

**Returns:**

List of ADC RMS power values (one per |drone|)

**Get Available Disk Space**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.get_avail_space
   :noindex:

**Returns:**

List of available disk space on each |RFSoC| board in GB

**Get Board Temperatures**

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.get_temps
   :noindex:

**Returns:**

Tuple of (power supply temperatures, programmable logic temperatures) in °C for all boards
