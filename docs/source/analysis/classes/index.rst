Data Classes
============

The analysis library organizes data into a hierarchy of specialized classes, each designed to work with a specific type of |RFSoC| data product. These classes handle file location, lazy data loading, and provide methods tailored to the data type.

Overview
--------

Class Hierarchy
^^^^^^^^^^^^^^^

The analysis class hierarchy has two main branches:

**Data subclasses** (inherit from base ``Data`` class):

- ``Sweep`` — intermediate class for frequency-domain sweeps

  - ``VNA`` — full 512 MHz bandwidth sweeps
  - ``Target`` — per-tone frequency sweeps centered on detector tones

- ``Timestream`` — time-ordered detector readout (I/Q as function of time)

**Composite classes** (standalone, combine multiple data types):

- ``Detector`` — bridges VNA, Target, and Timestream data for calibration and analysis
- ``Network`` — aggregates multiple Detector objects for array-level analysis

Workflow
^^^^^^^^

A typical analysis workflow follows this progression:

1. Load a frequency sweep (``VNA`` or ``Target``) to characterize the detector response
2. Optionally load a ``Timestream`` for noise and dynamics analysis
3. Combine sweep and timestream data in a ``Detector`` object for cross-dataset analysis and calibration
4. For measurements across changing conditions, use ``Network`` to aggregate multiple ``Detector`` objects

Classes
-------

.. toctree::
   :maxdepth: 2

   data
   sweep
   tod
   detector
   network