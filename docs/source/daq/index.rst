Data Acquisition
================

.. raw:: html

    <h3 style="margin-top: 0.5em; margin-bottom: 0.5em; font-weight: 600;">Overview</h3>

The **ccatkidlib** data acquisition (DAQ) library is used for high-level control of Xilinx ZCU111 Radio Frequency System on a Chip (|RFSoC|) boards. With the `primecam_readout <https://github.com/TheJabur/primecam_readout>`_ firmware,
heterodyne readout with a single |RFSoC| board can be used to measure the complex forward transmission (:math:`S_{21} = I + iQ`) through up to four radio frequency (RF) chains (referred to as |drone|\ s). Each |drone| transmits a superposition of up to 1000 RF waves with each individual RF wave referred to as a |tone|.
The |RFSoC| board(s) can be used for :math:`S_{21}` readout of any RF system, but many of the **ccatkidlib** DAQ commands are specifically geared towards frequency-division multiplexed readout of kinetic inductance detectors (|KID|\ s).

.. raw:: html

    <h3 style="margin-top: 1.5em; margin-bottom: 0.5em; font-weight: 600;">Getting Started</h3>

If you are new to **ccatkidlib** DAQ, start with the :doc:`quickstart_example` page for practical code examples and common workflows.

.. raw:: html

    <h3 style="margin-top: 1.5em; margin-bottom: 0.5em; font-weight: 600;">Reference</h3>

For more detailed documentation on specific topics, refer to the following pages:

- :doc:`Configuration Files <configs>` —  Contents of system and analysis configuration files
- :doc:`DAQ Commands <commands/index>` — Available DAQ methods and operations
- :doc:`Output Files <save>` — Output data file formats and data directory organization




.. toctree::
   :hidden:
   :maxdepth: 2

   quickstart_example
   configs
   commands/index
   save