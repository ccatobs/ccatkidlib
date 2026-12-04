Sweep
=====

The ``Sweep`` class is an intermediate class in the analysis hierarchy that groups frequency-domain sweep data types (``VNA`` and ``Target``). It subclasses ``Data`` and adds shared plotting methods for visualizing frequency sweeps.

.. important::
   ``Sweep`` is an intermediate class and should not be instantiated directly. Use the specific subclasses instead: ``VNA`` or ``Target``.

Shared Methods
--------------

Both ``VNA`` and ``Target`` implement the following plotting methods:

``plot(x_dim, y_dim, **kwargs)``
  Create a generic sweep plot with configurable x/y dimensions, grouping, overlay, area overlays, and save options

``mag_plot(**kwargs)``
  Plot magnitude ``|S21|`` vs frequency

``phase_plot(**kwargs)``
  Plot phase :math:`\arctan(Q/I)` vs frequency

``IQ_plot(**kwargs)``
  Plot |Q| vs |I| (or polar: phase vs magnitude)

Shared Properties
-----------------

f (property)
  Frequency data of the sweep as a Polars DataFrame

det_f (property)
  Detected or tuned |KID| frequencies (populated by ``find_detectors`` or ``tune_tone_placement``)

VNA
---

The ``VNA`` class handles full-bandwidth frequency sweeps across all tones in the measurement comb, covering the entire 512 MHz readout band.

Instantiation
^^^^^^^^^^^^^

.. code-block:: python

    vna = VNA(com_to="1.1", data_type="vna", timestamp=1234567890)

Data Format
^^^^^^^^^^^

VNA sweep data is stored as a flat array with columns ``frequency``, ``I``, and ``Q`` — not split into individual tones. This provides a view of all tones and noise across the band simultaneously.

Key Methods
^^^^^^^^^^^

cable_delay (property)
  Compute the RF chain cable delay in nanoseconds from the phase slope off-resonance

stitch_phase(threshold, stitch_percent, recalc)
  Remove phase wrapping and bin-edge discontinuities; returns a *Polars* LazyFrame with stitched phase

stitch_mag(stitch_percent, med_win, recalc)
  Remove magnitude bin-edge discontinuities; returns a *Polars* LazyFrame

filter_det_f(phase_threshold, recalc)
  Filter out spurious resonance candidates (noise artefacts) based on phase slope

Target
------

The ``Target`` class handles detector-centric frequency sweeps, where the comb is swept over a narrow bandwidth centered on each |tone|.

Instantiation
^^^^^^^^^^^^^

.. code-block:: python

    targ = Target(com_to="1.1", tones=-1, data_type="targ", timestamp=1234567890)

The ``tones`` argument specifies which tones to load:

- ``-1`` (default): load all tones individually (creates per-tone columns)
- ``None``: load data unsplit into individual tones
- ``[list of tone indices]``: load a subset of tones

Data Format
^^^^^^^^^^^

By default, target sweep data is split into separate frequency, |I|, and |Q| columns per tone, following the naming convention ``{dim}_{tone_number_zero_padded}``. This enables efficient per-tone analysis.

Key Attributes
^^^^^^^^^^^^^^

properties (cached property)
  *Polars* DataFrame with per-tone scalar results (e.g., resonance frequency, quality factor, fit parameters)

Fitting Methods
^^^^^^^^^^^^^^^

complex_fit(prefix, recalc)
  Fit target sweep using complex forward transmission :math:`z = I + iQ`; returns fit parameters DataFrame

phase_fit(prefix, recalc)
  Fit target sweep using the resonator phase response :math:`\arctan(Q/I)`; returns fit parameters DataFrame

IQ_circle_fit(prefix, recalc)
  Fit the |KID| response circle in the IQ plane; returns circle center, radius, and other geometry

linewidth_fit(prefix, recalc)
  Fit |KID| linewidth vs readout power using a two-component model; returns power-dependent linewidth

Geometry Methods
^^^^^^^^^^^^^^^^

cable_delay(prefix, recalc)
  Estimate RF chain electrical delay from off-resonance phase slope

cable_gain(prefix, recalc)
  Estimate RF chain gain from off-resonance magnitude slope

mismatch_angle(prefix, recalc)
  Estimate impedance-mismatch rotation angle from IQ circle endpoints

mismatch_dist(prefix, recalc)
  Estimate impedance-mismatch distance from IQ circle endpoints

Linewidth Methods
^^^^^^^^^^^^^^^^^

linewidth(prefix, recalc)
  Compute |KID| half-linewidth from |I|/|Q| sweep data

coupling_linewidth(prefix, recalc)
  Compute coupling linewidth from total linewidth and IQ circle diameter

linewidth_shift(prefix, recalc)
  Compute linewidth shift relative to a linear background

Resonance Localization
^^^^^^^^^^^^^^^^^^^^^^

fwhm(prefix, recalc)
  Locate the full-width-half-maximum of the magnitude resonance

Data Processing
^^^^^^^^^^^^^^^

stitch_phase(prefix, threshold, recalc)
  Remove phase wrapping caused by ±π discontinuities; adds stitched phase column to ``.data``

res_trim(prefix, linewidth_col, recalc)
  Trim |I|/|Q| data to the region around the resonance based on linewidth

res_IQ_trim(prefix, linewidth_col, recalc)
  Trim IQ data based on resonance linewidth (IQ version)

Combining Targets
^^^^^^^^^^^^^^^^^

join(other_target)
  Combine two ``Target`` objects by concatenating their data and properties

.. seealso::
   - :doc:`data` — base class with common IQ operations
   - :doc:`detector` — combines Target, Timestream, and VNA data
   - :doc:`../../../api/ccatkidlib.analysis.core` — API reference
