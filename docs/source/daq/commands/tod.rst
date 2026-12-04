Time-Ordered Data Streams
==========================

Timestreams (also called time-ordered data, TOD) are the primary science data product, capturing detector response over time at high sampling rates. The timestream acquisition system supports two backends selected via the ``g3`` system configuration parameter: *rfsoc-streamer* (preferred) or *native* (fallback).

Acquiring Timestreams
----------------------

.. automethod:: ccatkidlib.rfsoc.rfsoc_daq.R.take_timestream
   :noindex:

**Common Parameters:**

- ``t_sec`` (float): Duration of timestream acquisition in seconds (required)
- ``tone_freqs`` (float | list[float] | str, optional): Custom |tone| frequencies (Hz). Default: use current comb
- ``g3`` (bool, optional): Whether to save as ``.g3`` files. Default from system config
- ``save_data`` (bool, optional): Whether to save data. Default from system config
- ``com_to`` (str | list[str], optional): Target |drone|\ s. Default: all |drone|\ s

**Example:**

.. code-block:: python

   # Basic 10-second timestream on all drones
   tod_files = RC.take_timestream(t_sec=10.0)

   # Longer acquisition with custom tones
   tod_files = RC.take_timestream(
       t_sec=60.0,
       tone_freqs=[4.0e9, 4.1e9, 4.2e9],
       g3=True,  # Use rfsoc-streamer backend
       com_to="1.1"
   )

**Returns:**

List of paths to saved timestream files (one per |drone|), or ``None`` if ``save_data=False``

**Backend Selection**

The backend used for timestream capture is determined by the system configuration:

- **rfsoc-streamer:** Set ``timestream.g3: True`` in system config (requires *rfsoc-streamer* package)
- **Native:** Set ``timestream.g3: False`` in system config (uses built-in UDP packet capture)

rfsoc-streamer Backend
----------------------

The *rfsoc-streamer* backend captures detector data as ``.g3`` files. This backend provides better performance and is recommended for large arrays.

**Requirements:**

- *rfsoc-streamer* package installed and configured for the |RFSoC| board
- Sufficient disk space for captured files
- ``timestream.g3: True`` in system configuration

**Configuration:**

- ``timestream.udp_ip``: IP address of control computer for packet reception
- ``timestream.udp_port``: UDP port for timestream packets
- ``timestream.g3``: Set to ``True`` to use this backend
- ``timestream.mv_g3``: Whether to move ``.g3`` files into *ccatkidlib* data directory (recommended ``True``)
- ``file_paths.g3_dir``: Directory where *rfsoc-streamer* saves ``.g3`` files

**Output Format:**

Data is saved as ``.g3`` files (frame-based format from SPT-3G/CMB-S4 collaborations). Files can be automatically moved to the *ccatkidlib* data tree via the ``mv_g3`` parameter.

Native Backend
--------------

The *native* backend is the fallback when *rfsoc-streamer* is unavailable or ``timestream.g3: False``. It captures raw UDP packets from the |RFSoC| board and saves detector data locally.

.. autoclass:: ccatkidlib.rfsoc.rfsoc_timestream.Streamer
   :members:
   :noindex:

**Configuration:**

- ``timestream.udp_ip``: IP address of control computer for packet reception
- ``timestream.udp_port``: UDP port for timestream packets
- ``timestream.file_rotation_time``: Duration of each ``.npy`` file in seconds (default: 600)
- ``timestream.save_interval``: Interval between buffer flushes to disk in seconds (default: 3)

**Output Format:**

Data is saved as ``.npy`` or ``.npz`` files, one per |drone| per timestream acquisition. Files are organized in the *ccatkidlib* data directory tree.

**Performance Note:**

The native backend is slower than *rfsoc-streamer* and is primarily provided as a fallback. For production use with multiple |drone|\ s, *rfsoc-streamer* is strongly recommended.

See Also
--------

For complete information on timestream output file structure and locations, see :doc:`../save`
