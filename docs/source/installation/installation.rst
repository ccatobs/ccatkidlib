Installation
============

*ccatkidlib* is a Python package for data acquisition and analysis of |KID| detectors on |RFSoC| boards. Installation and setup requires configuring both the |RFSoC| boards (via *primecam_readout*) and the control computer (via *primecam-ansible* and *ccatkidlib*).

Installing ccatkidlib
---------------------

**Option 1: Install from PyPI (when available)**

.. code-block:: bash

   pip install ccatkidlib

**Option 2: Install from source (development)**

.. code-block:: bash

   git clone <repository-url>
   cd ccatkidlib
   pip install -e .  # Editable install for development

**Option 3: Standard install**

.. code-block:: bash

   git clone <repository-url>
   cd ccatkidlib
   pip install .

After Installation
-------------------

Verify the installation by importing the library:

.. code-block:: python

   from ccatkidlib.rfsoc import R
   from ccatkidlib.analysis import Detector

RFSoC Board Setup
-----------------

*ccatkidlib* requires properly configured |RFSoC| boards running *primecam_readout* firmware and software. For complete RFSoC board setup instructions, refer to the `primecam_readout documentation <https://github.com/TheJabur/primecam_readout>`_. The setup process includes:

- **Firmware Installation**: PYNQ image deployment to microSD card
- **Network Configuration**: Static IP assignment and SSH access
- **primecam_readout Deployment**: Software installation and configuration on the board
- **Systemd Services**: Automatic startup for board and drone processes
- **Digital Attenuator Control**: Optional PySerial installation for attenuator support

Control Computer Setup
----------------------

For complete control computer setup instructions (including OS installation, networking, user management, OCS service setup, and optional RAID storage), refer to the `primecam-ansible setup guide <https://github.com/ccatobs/primecam-ansible>`_.

**Setup Infrastructure with primecam-ansible:**

.. code-block:: bash

   # Follow primecam-ansible documentation to:
   # - Create OCS and PCS users
   # - Set up Python virtual environments
   # - Install Docker and docker-compose
   # - Configure Redis server
   # - Deploy OCS services
   # - Set up data storage and NFS mounts

**Interface with Dependencies:**

After *primecam-ansible* setup completes, configure *ccatkidlib* to interface with these systems:

SSH Key Setup for RFSoC Access
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Set up passwordless SSH access to |RFSoC| boards:

.. code-block:: bash

   # Generate SSH key (if not already done by primecam-ansible)
   ssh-keygen -f ~/.ssh/id_ecdsa -t ecdsa -b 521

   # Copy public key to each RFSoC board
   ssh-copy-id -i ~/.ssh/id_ecdsa.pub xilinx@192.168.2.1<XX>

   # Test access
   ssh xilinx@192.168.2.1<XX> "echo 'SSH access working'"

   # (Optional) Create aliases for quick access
   cat >> ~/.bash_aliases << 'EOF'
   alias rfsoc1='ssh xilinx@192.168.2.101'
   alias rfsoc2='ssh xilinx@192.168.2.102'
   # ... add aliases for other boards
   EOF

primecam_readout Interfacing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Verify *primecam_readout* is properly configured:

.. code-block:: bash

   # Verify primecam_readout installation
   ls -la ~/git/primecam_readout/

   # Check master drone list is configured
   cat ~/git/primecam_readout/master_drone_list.yaml
   # Should list all drones in format: 'XX+Y.Z': {ip: 192.168.2.1<XX>, to_run: true}

   # Test OCS connection (queen agent should be running)
   docker ps | grep queen

   # Test a simple command via OCS
   python3 -c "from ocs.ocs_client import OCSClient; c = OCSClient('queens'); print(c.agent)"

OCS/PCS Configuration
^^^^^^^^^^^^^^^^^^^^^

Ensure OCS/PCS environment variables are set:

.. code-block:: bash

   # Add to ~/.bashrc for ocs and pcs users
   export OCS_CONFIG_DIR="/home/ocs/git/pcs-deployment-configs/mod-cam"
   export OCS_INSTANCE_TAG="mod-cam"

   # Verify configuration is accessible
   ls -la $OCS_CONFIG_DIR

Network and Data Transfer Setup
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Configure network paths for data transfer from |RFSoC| boards:

.. code-block:: bash

   # Verify NFS mounts are accessible (from data-modcam)
   mount | grep nfs
   # Should show /ccatkidlib and other data directories mounted

   # Set up data directory permissions
   sudo chown pcs:pcs /mnt/md0/ccatkidlib  # (or appropriate data mount)
   sudo chmod 755 /mnt/md0/ccatkidlib

   # Test network connectivity to RFSoC boards
   for i in {1..4}; do ping -c 1 192.168.2.1$i && echo "Board $i reachable"; done

Precision Time Protocol (PTP) Setup
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

PTP synchronizes the control computer's clock with |RFSoC| boards for accurate timestamping. Configure PTP on the control computer:

**Install PTP Tools:**

.. code-block:: bash

   # Install linuxptp package
   sudo apt install linuxptp

**Configure ptp4l (PTP daemon):**

.. code-block:: bash

   # Edit PTP configuration
   sudo nano /etc/linuxptp/ptp4l.conf

   # Ensure this configuration is set:
   # [global]
   # ptp_minor_version=0  # Force PTP 2.0 for compatibility

**Configure ptp4l systemd service:**

.. code-block:: bash

   # Edit the ptp4l service file
   sudo nano /etc/systemd/system/ptp4l@.service

   # Ensure it looks like:
   # [Unit]
   # Description=PTP daemon on %i
   # After=network.target
   #
   # [Service]
   # Type=simple
   # ExecStart=/usr/sbin/ptp4l -f /etc/linuxptp/ptp4l.conf -i %i
   # Restart=always
   #
   # [Install]
   # WantedBy=multi-user.target

   # Enable and start ptp4l on the control network interface (e.g., eno2np1)
   sudo systemctl daemon-reload
   sudo systemctl enable ptp4l@eno2np1.service
   sudo systemctl start ptp4l@eno2np1.service

**Configure phc2sys (Hardware Clock to System Clock sync):**

.. code-block:: bash

   # Edit the phc2sys service file
   sudo nano /etc/systemd/system/phc2sys@.service

   # Ensure it looks like:
   # [Unit]
   # Description=Sync system clock to PTP hardware clock on %i
   # After=ptp4l@%i.service
   # Requires=ptp4l@%i.service
   #
   # [Service]
   # Type=simple
   # ExecStart=/usr/sbin/phc2sys -s %i -w -c CLOCK_REALTIME
   # Restart=always
   #
   # [Install]
   # WantedBy=multi-user.target

   # Enable and start phc2sys
   sudo systemctl enable phc2sys@eno2np1.service
   sudo systemctl start phc2sys@eno2np1.service

**Configure System NTP (chrony):**

.. code-block:: bash

   # Install chrony for NTP synchronization
   sudo apt install chrony

   # Edit chrony configuration
   sudo nano /etc/chrony/chrony.conf

   # Ensure NTP servers are configured and chrony syncs to UTC

   # Enable and start chrony
   sudo systemctl enable chrony.service
   sudo systemctl start chrony.service

   # Check synchronization status
   chronyc tracking
   # Should show synchronization is healthy

**Verify PTP Synchronization:**

.. code-block:: bash

   # Check ptp4l status
   sudo systemctl status ptp4l@eno2np1.service
   # Should show ptp4l running with low time offset (< 100 ns)

   # Check system time synchronization
   timedatectl status
   # Should show NTP enabled and synchronized

   # Restart RFSoC board startup service
   ssh xilinx@192.168.2.1<XX> "sudo systemctl restart startup_board.service"

   # Verify RFSoC has synchronized time
   ssh xilinx@192.168.2.1<XX> "timedatectl status"
   # Should show time synchronized via ptp4l

rfsoc-streamer Configuration (Optional)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If using the *rfsoc-streamer* backend for timestream data:

.. code-block:: bash

   # Verify rfsoc-streamer is installed
   docker ps | grep rfsoc-streamer

   # Check stream configuration
   cat $OCS_CONFIG_DIR/docker-compose.yml | grep -A 10 rfsoc-streamer

   # Verify g3 output directory exists
   mkdir -p /mnt/md0/g3
   sudo chown pcs:pcs /mnt/md0/g3

Diagnostic Check: Verify primecam_readout Stack
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before proceeding with *ccatkidlib* installation, verify the complete *primecam_readout* stack is working:

.. code-block:: bash

   # Change to primecam_readout source directory
   cd ~/git/primecam_readout/src

   # Set NCLO (Local Oscillator frequency) for board XX
   python3 queen_cli.py 20 <XX+1> -a 500

   # Write new VNA comb
   python3 queen_cli.py 31 <XX+1>

   # Write custom comb from VNA comb
   python3 queen_cli.py 35 <XX+1>

   # Run VNA sweep (full 512 MHz bandwidth)
   python3 queen_cli.py 40 <XX+1>

   # Find resonators from VNA sweep
   python3 queen_cli.py 50 <XX+1>

   # Write target comb (centered on resonators)
   python3 queen_cli.py 32 <XX+1>

   # Run target sweep (narrow bandwidth around resonators)
   python3 queen_cli.py 42 <XX+1>

**On RFSoC Board:** Verify file permissions are correct:

.. code-block:: bash

   # SSH into RFSoC
   ssh xilinx@192.168.2.1<XX>

   # Change owner and group of primecam_readout directories
   sudo chown -R xilinx:xilinx ~/primecam_readout

   # Verify data files were created in sweep results
   ls -la ~/primecam_readout/src/tmp/

**Expected Results:**

If the diagnostic checks pass successfully:
- All queen_cli.py commands complete without errors
- VNA and target sweep data files are created
- RFSoC board responds to all commands
- File permissions allow xilinx user to access data

If any errors occur, troubleshoot the *primecam_readout* setup (not *ccatkidlib*) before proceeding.

**ccatkidlib Installation:**

After infrastructure and dependency interfaces are configured and primecam_readout diagnostics pass, follow these steps to install *ccatkidlib*:

1. Create a Python Virtual Environment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   # Create virtual environment for ccatkidlib in pcs user home
   source ~/.venv_pcs/bin/activate
   # (or create a fresh one if needed)
   virtualenv ~/venv_ccatkidlib
   source ~/venv_ccatkidlib/bin/activate

   # (Optional) Add activation to .bashrc for auto-activation
   echo "source ~/venv_ccatkidlib/bin/activate" >> ~/.bashrc

2. Install ccatkidlib and Dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   # Activate virtual environment
   source ~/venv_ccatkidlib/bin/activate

   # Install from PyPI (when available)
   pip install ccatkidlib

   # OR install from source for development
   git clone <repository-url>
   cd ccatkidlib
   pip install -e .

For detailed dependency information, see :doc:`dependencies`.

3. Create Configuration Files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create system and drone configuration files for your instrument:

.. code-block:: bash

   # Create configuration directory
   mkdir -p ~/ccatkidlib_config
   cd ~/ccatkidlib_config

   # Copy example configuration files from ccatkidlib
   cp ~/git/ccatkidlib/ccatkidlib/rfsoc/example_system_config.yaml system_config.yaml
   cp ~/git/ccatkidlib/ccatkidlib/rfsoc/example_drone_config.yaml drone_config.yaml

   # Edit for your instrument setup
   nano system_config.yaml
   nano drone_config.yaml

Key configuration sections include:

- ``rfsoc``: |RFSoC| board settings (board IDs, drone count)
- ``timestream``: Timestream backend configuration (native vs. rfsoc-streamer)
- ``io``: File paths, logging, measurement names
- ``tuning``: Detector finding and tuning parameters

For detailed configuration documentation, see :doc:`../daq/configs`.

4. Set Environment Variables
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Point *ccatkidlib* to your system configuration:

.. code-block:: bash

   export CCATKIDLIB_SYSTEM_CONFIG=~/ccatkidlib_config/system_config.yaml

   # (Optional) Add to .bashrc for persistence
   echo "export CCATKIDLIB_SYSTEM_CONFIG=~/ccatkidlib_config/system_config.yaml" >> ~/.bashrc

5. Configure Data Storage
^^^^^^^^^^^^^^^^^^^^^^^^^^

Ensure adequate disk space for data files:

.. code-block:: bash

   # Create data directory (typically on NFS mount from data-modcam)
   mkdir -p /path/to/data/ccatkidlib
   chmod 755 /path/to/data/ccatkidlib

   # Update root_dir in your system configuration to point to data directory
   # root_dir: /path/to/data/ccatkidlib

For information on data file organization and storage requirements, see :doc:`../daq/save`.

6. Verify Installation
^^^^^^^^^^^^^^^^^^^^^^

Test that *ccatkidlib* can connect to configured |RFSoC| boards:

.. code-block:: bash

   # Activate virtual environment
   source ~/venv_ccatkidlib/bin/activate

   # Test import
   python3 -c "from ccatkidlib.rfsoc import R; print('ccatkidlib imported successfully')"

   # Test instantiation (requires primecam_readout and OCS to be running)
   python3 -c "from ccatkidlib.rfsoc import R; RC = R(); print('R object created:', RC)"

   # Verify configuration is loaded
   python3 -c "from ccatkidlib.rfsoc import R; RC = R(); print('Drones:', RC.drone_list)"

Quick Start
-----------

After installation and configuration are complete:

.. code-block:: bash

   # Activate virtual environment
   source ~/venv_ccatkidlib/bin/activate

   # Start data acquisition
   python3 << 'EOF'
   from ccatkidlib.rfsoc import R
   RC = R()

   # Take a quick VNA sweep on all drones
   vna_files = RC.take_vna_sweep(com_to="all")
   print(f"VNA sweep files: {vna_files}")
   EOF

For comprehensive usage examples and command reference, see the :doc:`../daq/index` page.

For troubleshooting common installation and operation issues, see the :doc:`troubleshooting` page.
