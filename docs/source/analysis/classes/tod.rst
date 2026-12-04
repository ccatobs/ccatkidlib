Timestream
==========

The ``Timestream`` class handles time-ordered detector readout data, capturing the complex transmission response (|I| and |Q| components) for each |tone| as a function of time. Timestream data is loaded from ``.g3`` files and enables noise characterization, spectral analysis, and detector dynamics studies.

Instantiation
-------------

.. code-block:: python

    stream = Timestream(com_to="1.1", tones=-1, start=0, end=-1, timestamp=1234567890)

The ``tones`` argument specifies which tones to load:

- ``-1`` (default): load all tones individually
- ``[list of tone indices]``: load a subset of tones

The ``start`` and ``end`` arguments specify a time window (in seconds):

- ``start=0``: beginning of the timestream
- ``end=-1``: end of the timestream (load all data)
- ``end=100``: load only the first 100 seconds

Key Attributes
--------------

tones (list[int])
  List of tones with loaded timestreams

start (float)
  Start time of loaded timestreams in seconds (0 = beginning)

end (float)
  End time relative to start in seconds

packet_counts (list[int])
  Packet numbers of loaded timestreams

data (pl.DataFrame)
  Loaded (and transformed) timestream data, lazily loaded via cached property

properties (pl.DataFrame)
  Per-tone timestream properties, lazily computed

sampling_freq (float)
  Sampling frequency in Hz (from drone IO configuration)

Time Columns
------------

Timestream objects provide multiple representations of time:

t (property)
  Raw timestamp column as a *Polars* DataFrame

dt (property)
  Datetime-typed timestamp column

zt (property)
  Zero-referenced time column (relative to start of timestream)

Spectral Analysis
-----------------

The ``Timestream`` class provides methods for computing power spectral densities (PSDs) and fast Fourier transforms (FFTs):

psd(col_name, prefix, recalc)
  Compute the power spectral density of a data column using Welch's method

psd_trim(freq_min, freq_max, prefix, recalc)
  Trim a previously computed PSD to a frequency sub-range

fft(col_name, prefix, recalc)
  Compute the FFT amplitude of a data column

Detector Analysis
-----------------

timestream_angle(prefix, recalc)
  Compute the |I|/|Q| phase angle of the timestream centre (median |I|/|Q|) per tone

Per-Tone Properties
-------------------

properties (cached property)
  *Polars* DataFrame with per-tone scalar results (e.g., noise PSD, mean phase angle)

get_properties(cols, include, exclude)
  Retrieve specified columns/rows from the properties DataFrame

Plotting Methods
----------------

``stream_plot(col_name, **kwargs)``
  Plot a data column as a function of time

``IQ_plot(**kwargs)``
  Plot |Q| vs |I| (or polar: phase vs magnitude)

``mag_plot(**kwargs)``
  Plot |I|/|Q| magnitude vs tone frequency

``phase_plot(**kwargs)``
  Plot |I|/|Q| phase angle vs tone frequency

``psd_plot(col_name, **kwargs)``
  Plot the power spectral density of a data column

``fft_plot(col_name, **kwargs)``
  Plot the FFT amplitude of a data column

Data Processing
---------------

load_frame(frame_index)
  Extract |I|, |Q|, and timestamp arrays from a single G3 scan frame

Combining Timestreams
---------------------

join(other_stream)
  Combine two ``Timestream`` objects by merging their data and properties

.. seealso::
   - :doc:`data` — base class with common IQ operations
   - :doc:`detector` — combines Timestream, Target, and VNA data
   - :doc:`../../../api/ccatkidlib.analysis.core` — API reference