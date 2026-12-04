Network
=======

The ``Network`` class is a standalone class (not a subclass of ``Data``) designed for array-level analysis of multiple ``Detector`` objects. It aggregates detector data into a single *Polars* DataFrame, enabling cross-detector comparison and analysis across changing conditions (e.g., attenuation sweeps, temperature variations).

Instantiation
-------------

.. code-block:: python

    # Initialize from session IDs
    net = Network(com_to="1.1", sess_ids=["sess_1", "sess_2", "sess_3"],
                  include_streams=True, include_targs=True)

    # Or provide pre-built Detector objects
    detectors = [det1, det2, det3]
    net = Network(com_to="1.1", detectors=detectors)

The ``include_streams`` and ``include_targs`` arguments control which data types are loaded:

- ``include_streams=True``: load timestream data (also loads associated target sweeps)
- ``include_targs=True``: load all target sweeps (whether or not timestreams are present)
- Both can be ``True`` to load all available data

Key Attributes
--------------

data (pl.DataFrame)
  *Polars* DataFrame with one row per ``Detector`` object, containing detector data and computed results

analysis_cfg (dict)
  Analysis configuration dictionary

viz_cfg (dict)
  Visualization configuration dictionary

fig_dir (property)
  Directory where figures should be saved (created if absent)

pickle_dir (property)
  Directory where pickle files should be saved (created if absent)

Adding Configuration Columns
-----------------------------

The ``.data`` DataFrame can be extended with metadata from the ccatkidlib configuration files:

add_columns(data_cols)
  Add columns to ``.data`` by pulling values from ``ext_cfg`` or ``drone_cfg`` fields specified in the analysis configuration

Example:

.. code-block:: python

    # Pull 'attenuation' field from drone config into .data
    net.add_columns(['attenuation', 'frequency'])

Combining Detector Properties
-----------------------------

combine_properties()
  Concatenate all detectors' ``.properties`` DataFrames into a single *Polars* DataFrame for array-level statistics

Visualization
-------------

``plot(func, *args, **kwargs)``
  Create a Holoviews figure by running ``func`` on all detectors in ``.data`` with shared parameters; aggregates results for array-level visualization

.. seealso::
   - :doc:`detector` — single-detector analysis
   - :doc:`../../../api/ccatkidlib.analysis.core` — API reference