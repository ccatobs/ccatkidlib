Detector
========

The ``Detector`` class is a standalone class (not a subclass of ``Data``) that bridges multiple data types, combining |VNA|, Target, and Timestream data for a set of physical |KID|\ s. It enables cross-dataset analysis, detector calibration, fitting, and parameter extraction.

Instantiation
-------------

.. code-block:: python

    # With all data types
    det = Detector(com_to="1.1", dets=-1,
                   vna_timestamp=1234567890,
                   targ_timestamp=1234567891,
                   stream_timestamp=1234567892)

A ``Detector`` must always have a ``Target`` but optionally includes a ``VNA`` and ``Timestream``. If only timestream information is provided, the library automatically attempts to locate and load the corresponding target sweep file.

targ (Target)
  ``Target`` object (required)

Key Attributes
--------------

bid (str)
  |RFSoC| board that collected the data

drid (str)
  |RFSoC| |drone| that collected the data

tones (list[int])
  List of detectors in this analysis

stream (Timestream | None)
  ``Timestream`` object (optional)

targ (Target)
  ``Target`` object (required)

vna (VNA | None)
  ``VNA`` object (optional)

analysis_cfg (dict)
  Analysis configuration dictionary

viz_cfg (dict)
  Visualization configuration dictionary

cable_delay (float | None)
  RF chain cable delay in nanoseconds

properties (pl.DataFrame)
  Per-tone detector properties DataFrame

Cable Delay Pipeline
--------------------

The detector calibration pipeline typically begins with cable delay compensation:

cable_delay (property)
  Compute or estimate the RF chain cable delay from VNA phase data or Target off-resonance phase slope

IQ Calibration Pipeline
-----------------------

After cable delay correction, the IQ calibration pipeline transforms the target sweep data from raw |I|/|Q| to detector-centric coordinates:

IQ_unwind(prefix, recalc)
  Remove cable electrical delay from target sweep and/or timestream |I|/|Q| data

IQ_norm(prefix, recalc)
  Divide out cable baseline (magnitude and phase) from |I|/|Q| data

IQ_circle_origin(prefix, recalc)
  Rotate and center the target-sweep |I|/|Q| circle onto the real axis at the origin

IQ_circle_rotate(angle, prefix, recalc)
  Rotate the target sweep circle in the |I| plane around its center by ``angle``

IQ_circle_natural(prefix, recalc)
  Shift an origin-centered |I|/|Q| circle to natural resonator coordinates

IQ_circle_tail(prefix, recalc)
  Shift an origin-centered |I|/|Q| circle so the on-resonance tail sits at the origin

IQ_circle_diss_corr(prefix, recalc)
  Apply dissipation correction to origin-centered |I|/|Q| circle data

Phase-to-Frequency Conversion
-----------------------------

Convert timestream phase data to frequency shift using target sweep phase response:

phase_spline(prefix, recalc)
  Interpolate target-sweep phase vs frequency and store splines in properties for later use

phase_to_f(prefix, recalc)
  Convert timestream phase data to frequency via a target-sweep spline

frac_f(col_name, prefix, recalc)
  Convert frequency data to fractional frequency shift :math:`\delta f / f_0`

linear_frac_f(col_name, prefix, recalc)
  Estimate fractional frequency shift linearly from origin-centered |I|/|Q| position

Properties and Analysis
-----------------------

properties (cached property)
  *Polars* DataFrame with per-tone detector properties (quality factors, resonance frequencies, fit parameters)

get_properties(cols, include, exclude)
  Retrieve specified columns/rows from the properties DataFrame

properties_histogram(col_name, bins, range)
  Calculate histogram of a detector property across all tones

properties_histogram_plot(col_name, **kwargs)
  Plot a histogram of a detector property

Combining Detectors
-------------------

join(other_detector)
  Combine two ``Detector`` objects by concatenating their data

.. seealso::
   - :doc:`sweep` — Target and VNA sweep data
   - :doc:`tod` — Timestream data
   - :doc:`network` — array-level analysis combining multiple detectors
   - :doc:`../../../api/ccatkidlib.analysis.core` — API reference