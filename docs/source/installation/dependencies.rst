Dependencies
============

*ccatkidlib* has three key external dependencies for data acquisition. Analysis-only installations do not require the data acquisition dependencies.

primecam_readout
----------------

**Purpose**: Provides FPGA firmware and low-level Python software for controlling Xilinx ZCU111 |RFSoC| boards.

**Status**: Required for data acquisition

**Installation**: Follow the official *primecam_readout* documentation. Installation is required on:
- The control computer running *ccatkidlib*
- Each |RFSoC| board used for data acquisition

**Key Configuration**: Each |RFSoC| must have *primecam_readout* firmware deployed and software services configured. See the :doc:`installation` page for detailed setup instructions.

**External Resources**

- *primecam_readout* repository: https://github.com/TheJabur/primecam_readout
- Xilinx PYNQ documentation: https://pynq.readthedocs.io/

Observatory Control System (OCS)
--------------------------------

**Purpose**: Agent-based inter-process communication layer for OCS infrastructure.

**Status**: Required for data acquisition

**Installation**: See the `OCS documentation <https://github.com/simonsobs/ocs>`_ for installation and setup instructions.

**How *ccatkidlib* uses OCS**: *ccatkidlib* communicates with *primecam_readout* firmware through the OCS agent interface via the ``OCSClient`` class. The control computer runs an OCS agent that handles DAQ commands and status monitoring for all connected |RFSoC| boards.

**External Resources**

- OCS repository: https://github.com/simonsobs/ocs
- OCS agent documentation: https://ocs.readthedocs.io/

rfsoc-streamer
---------------

**Purpose**: Enables high-performance timestream (time-ordered data) output in `.g3` format (frame-based format from SPT-3G collaboration).

**Status**: Optional (recommended for large arrays)

**Installation**: Follow *rfsoc-streamer* setup documentation. Without it, *ccatkidlib* uses a native UDP backend that saves timestream data as `.npy` or `.npz` files.

**Benefits**:
- Native multi-|drone| data support
- Full metadata integration
- Standardized g3 format from SPT-3G/CMB-S4 collaboration

**Configuration**: Set ``timestream.g3: True`` in the system configuration to enable *rfsoc-streamer* backend. See :ref:`daq_configs` for details.

**External Resources**

- *rfsoc-streamer* repository: https://github.com/ccatobs/rfsoc-streamer