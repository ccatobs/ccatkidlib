Analysis Routines
=================

The ``analysis/routines`` module provides higher-level analysis workflows and utilities for common detector analysis tasks. These routines operate on the core data classes and implement domain-specific analysis pipelines.

All routines follow the common analysis patterns described in :doc:`working_with_large_data` (column prefixes, include/exclude, recalculation, caching, multiprocessing, and pickling).

Detector Properties
-------------------

The ``properties`` module handles detection and analysis of bifurcated detectors (detectors exhibiting multi-modal resonance response):

``is_bifurcated(targ, prefix, bifurcation_threshold, ...)``
  Detect bifurcated detectors in a Target sweep by analyzing resonance lineshape statistics

Common Utilities
----------------

The ``common`` module provides shared utility functions used across multiple routines:

``IQ_circle_origin(det, prefix, ...)``
  Transform IQ data to origin-centered resonator coordinates

``phase_to_ff(det, ...)``
  Convert phase data to fractional frequency shift

``IQ_noise(stream, ...)``
  Analyze IQ noise characteristics from timestream data

Detector Tuning
---------------

The ``tune`` module provides optimization methods for detector parameters:

``max_linewidth_dist_f(net, ...)``
  Optimize parameters to maximize linewidth measurement distance in frequency space

``max_IQ_dist_f(net, ...)``
  Optimize parameters to maximize IQ distance measurement

.. seealso::
   - :doc:`classes/detector` — Detector class for multi-data-type analysis
   - :doc:`classes/network` — Network class for array-level analysis
   - :doc:`../api/ccatkidlib.analysis.routines` — API reference
