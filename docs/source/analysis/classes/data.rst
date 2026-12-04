Data
====

The ``Data`` base class is the root of the analysis class hierarchy. It represents a single |RFSoC| data product (such as a frequency sweep or timestream) and provides universal attributes and methods for all data types. ``Data`` handles file location and verification, lazy loading of |RFSoC| data into *Polars* DataFrames, and common transformations on IQ (in-phase/quadrature) data.

.. important::
   ``Data`` is a base class and should not be instantiated directly. Use the specific subclasses instead: ``VNA``, ``Target``, or ``Timestream``.

Instantiation
-------------

A ``Data`` object is initialized by specifying a |drone| identifier (``com_to``) and either:

- The full path to the data file(s) via ``data_path``, **or**
- Both ``data_type`` (``'vna'``, ``'targ'``, or ``'timestream'``) and ``timestamp``

The object locates the data file(s) and their associated configuration files without loading them into memory. File existence is verified, but data is loaded lazily on first access.

.. code-block:: python

    # Initialize by full path
    data = Data(com_to="1.1", data_path="/path/to/data.npy")

    # Initialize by timestamp and type
    data = Data(com_to="1.1", data_type="targ", timestamp=1234567890)

Key Attributes
--------------

``Data`` objects store the following attributes:

bid (str)
  |RFSoC| board that collected the data

drid (str)
  |RFSoC| |drone| that collected the data

tones (list[int] | None)
  List of tones present in the data. ``None`` for data products not split into individual tones

padding (int)
  Number of zero-padding digits in per-tone column names (e.g., ``I_0007``)

data_path (Path)
  Path to the data file

timestamp (int)
  Unix timestamp of the data file

analysis_cfg (dict)
  Loaded analysis configuration YAML

viz_cfg (dict)
  Loaded visualization configuration YAML

Lazy Data Loading
-----------------

The underlying *Polars* DataFrame is loaded lazily via the ``.data`` cached property:

.. code-block:: python

    # Accessing .data triggers loading
    df = data.data

    # Subsequent accesses return the cached DataFrame
    df2 = data.data  # Already in memory

The DataFrame contains columns for frequency (or time), in-phase (|I|), and quadrature (|Q|) components, with per-tone columns following the naming convention ``{prefix}_{data_name}_{tone_number_zero_padded}``.

Tone Comb
---------

The ``.comb`` property provides a DataFrame with the tone frequencies, powers, and phases of the measurement comb:

.. code-block:: python

    comb_df = data.comb
    # Columns: frequency, power, phase (and other comb metadata)

IQ Operations
-------------

``Data`` provides methods for manipulating in-phase and quadrature components:

phase()
  Compute the phase angle :math:`\arctan(Q/I)` for a specified column

mag()
  Compute the magnitude :math:`\sqrt{I^2 + Q^2}` for a specified column

IQ_rotate(angle, col_I, col_Q)
  Rotate |I| and |Q| data by angle ``angle`` (in radians) around the origin

IQ_scale(scale_factor, col_I, col_Q)
  Scale |I| and |Q| data by ``scale_factor``

IQ_shift(shift_I, shift_Q, col_I, col_Q)
  Translate |I| by ``shift_I`` and |Q| by ``shift_Q``

IQ_trim(col_I, col_Q, sample_index_range)
  Trim rows outside a sample-index window

Generic Column Transformations
-------------------------------

``Data`` also provides general-purpose DataFrame operations:

scale(col_name, scale_factor)
  Multiply a column by a scale factor

shift(col_name, shift_value)
  Add a constant offset to a column

diff(col_name)
  Compute element-wise differences

savgol(col_name, window_length, polyorder)
  Apply a Savitzky–Golay filter to a column

linear_fit(col_name)
  Fit and return a linear model for a column

transform(transform_list)
  Apply a list of transformation functions to multiple columns at once

Aggregation
-----------

The ``agg`` method aggregates a data column to per-tone scalar results, storing them internally for later retrieval via ``get_properties``:

.. code-block:: python

    data.agg(operation='mean', col_name='mag', prefix='')

Supported operations: ``'mean'``, ``'median'``, ``'max'``, ``'min'``, ``'std'``.

Additional Methods
------------------

unpivot(col_names)
  Reshape a wide DataFrame (per-tone columns) to long format

join(other_data_obj)
  Concatenate two ``Data`` objects into one

get_prefix(col_name)
  Extract the prefix from a column name

.. seealso::
   - :doc:`sweep` — subclasses handling frequency sweep data
   - :doc:`tod` — subclass handling time-ordered data
   - :doc:`../../../api/ccatkidlib.analysis.core` — API reference
