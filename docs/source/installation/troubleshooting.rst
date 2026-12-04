Troubleshooting
===============

This page provides solutions for common issues encountered during *ccatkidlib* installation, setup, and operation.

RFSoC Board Connection Issues
------------------------------

**Cannot connect to |RFSoC| board**

- Check network connectivity and IP addresses
- Verify SSH keys are configured and in ``~/.ssh/``
- Confirm firewall rules allow SSH and data traffic
- Ensure primecam_readout and OCS services are running

**Solution steps:**

.. code-block:: bash

   # Test network connectivity to board
   ping 192.168.2.1<XX>

   # Test SSH access
   ssh xilinx@192.168.2.1<XX> "echo 'SSH working'"

   # Check SSH key permissions
   ls -la ~/.ssh/id_ecdsa*
   # Private key should be 600, public key should be 644

   # Verify board services are running
   ssh xilinx@192.168.2.1<XX> "systemctl status startup_board.service drone@1.service"

   # Check OCS queen agent is running
   docker ps | grep queen

**Drone connection issues**

- Verify drones are running: Check systemd services on |RFSoC| boards
- Check master_drone_list.yaml on control computer is updated
- Restart OCS agent: ``docker restart <queen_agent_name>``
- Review OCS logs for connection errors

**Solution steps:**

.. code-block:: bash

   # Verify drone services on RFSoC
   ssh xilinx@192.168.2.1<XX> "systemctl status drone@*.service"

   # Check drone output
   ssh xilinx@192.168.2.1<XX> "journalctl -u drone@1.service -n 20"

   # Verify master_drone_list.yaml
   cat ~/git/primecam_readout/master_drone_list.yaml

   # Restart queen agent
   docker restart <queen_agent_name>

   # Check OCS logs
   docker logs <queen_agent_name> | tail -50

Dependency Installation Issues
------------------------------

**Missing dependencies**

- Ensure *primecam_readout* and *ocs* are installed
- Check that the Python virtual environment is activated
- Verify pip packages: ``pip list | grep -E 'ccatkidlib|ocs|primecam'``

**Solution steps:**

.. code-block:: bash

   # Activate virtual environment
   source ~/venv_ccatkidlib/bin/activate

   # Verify ccatkidlib is installed
   python3 -c "import ccatkidlib; print(ccatkidlib.__file__)"

   # Check all required packages
   pip list | grep -E 'ccatkidlib|ocs|polars|numpy'

   # Reinstall if needed
   pip install --upgrade ccatkidlib

**OCS Connection Error**

- Verify OCS queen agent is running
- Check OCS configuration is correct
- Verify network connectivity to OCS host

**Solution steps:**

.. code-block:: bash

   # Check OCS is running
   docker ps | grep queen

   # Test OCS connection
   python3 -c "from ocs.ocs_client import OCSClient; c = OCSClient('queens'); print(c.agent)"

   # Check OCS config environment variable
   echo $OCS_CONFIG_DIR
   ls -la $OCS_CONFIG_DIR

   # View OCS queen agent logs
   docker logs <queen_agent_name> -f

Configuration Issues
--------------------

**Configuration file not found**

- Set the ``CCATKIDLIB_SYSTEM_CONFIG`` environment variable
- Or pass ``cfg_path`` explicitly to ``R()`` constructor
- Verify the file exists: ``echo $CCATKIDLIB_SYSTEM_CONFIG && ls -l $CCATKIDLIB_SYSTEM_CONFIG``

**Solution steps:**

.. code-block:: bash

   # Verify environment variable is set
   echo $CCATKIDLIB_SYSTEM_CONFIG

   # If not set, add to .bashrc
   echo "export CCATKIDLIB_SYSTEM_CONFIG=~/ccatkidlib_config/system_config.yaml" >> ~/.bashrc
   source ~/.bashrc

   # Verify file exists and is readable
   test -f $CCATKIDLIB_SYSTEM_CONFIG && echo "File exists" || echo "File not found"
   cat $CCATKIDLIB_SYSTEM_CONFIG | head -20

**Configuration syntax error**

- Check YAML file syntax (must be valid YAML)
- Verify all required keys are present
- Check indentation (spaces, not tabs)

**Solution steps:**

.. code-block:: bash

   # Validate YAML syntax
   python3 << 'EOF'
   import yaml
   with open("~/ccatkidlib_config/system_config.yaml") as f:
       try:
           yaml.safe_load(f)
           print("YAML is valid")
       except yaml.YAMLError as e:
           print(f"YAML error: {e}")
   EOF

   # Check for tab characters (should be spaces)
   grep -P '\t' ~/ccatkidlib_config/system_config.yaml
   # If output found, replace tabs with spaces

Data Acquisition Issues
-----------------------

**Data not being saved**

- Check disk space with ``df -h``
- Verify write permissions on data directory
- Confirm ``save_data: True`` in system configuration
- Check ``root_dir`` path is correct and accessible
- Verify firewall allows data transfer on configured UDP ports

**Solution steps:**

.. code-block:: bash

   # Check disk space
   df -h

   # Verify data directory exists and is writable
   test -w /mnt/md0/ccatkidlib && echo "Directory writable" || echo "Cannot write to directory"

   # Check configuration setting
   grep "save_data:" $CCATKIDLIB_SYSTEM_CONFIG

   # Verify root_dir in config matches actual path
   grep "root_dir:" $CCATKIDLIB_SYSTEM_CONFIG
   ls -la /path/to/data/ccatkidlib

   # Test file creation
   touch /mnt/md0/ccatkidlib/test.txt && rm /mnt/md0/ccatkidlib/test.txt && echo "Write test passed"

**UDP data not arriving**

- Check firewall rules on control computer
- Verify UDP port is not blocked
- Ensure MTU is set to 9000 on data network interface

**Solution steps:**

.. code-block:: bash

   # Check firewall rules
   sudo iptables -L -n | grep -E '4096|UDP'

   # Allow UDP on specific port (replace XXXX with actual port)
   sudo iptables -A INPUT -p udp -m udp --dport XXXX -j ACCEPT
   sudo iptables-save | sudo tee /etc/iptables/rules.v4

   # Check MTU setting
   ip link show eno2np1
   # Should show mtu 9000

   # Set MTU if needed (temporary)
   sudo ip link set dev eno2np1 mtu 9000

   # Persistent MTU setting
   sudo nano /etc/netplan/00-installer-config.yaml
   # Add: mtu: 9000 to the eno2np1 interface

timestream Data Issues
----------------------

**Timestream files not being created**

- Verify timestream backend is configured (native or rfsoc-streamer)
- Check ``timestream.udp_ip`` and ``timestream.udp_port`` settings
- Ensure data directory has sufficient space

**Solution steps:**

.. code-block:: bash

   # Check timestream configuration
   grep -A 5 "timestream:" $CCATKIDLIB_SYSTEM_CONFIG

   # Verify UDP port is correct
   netstat -tlnup | grep LISTEN

   # Check rfsoc-streamer if using g3 backend
   docker ps | grep rfsoc-streamer
   docker logs rfsoc-streamer | tail -20

   # Verify g3 output directory exists
   ls -la /mnt/md0/g3

**g3 file format issues (rfsoc-streamer backend)**

- Verify rfsoc-streamer is correctly installed and running
- Check stream configuration yaml
- Ensure STREAM_CONFIG_DIR environment variable is set

**Solution steps:**

.. code-block:: bash

   # Check rfsoc-streamer container
   docker ps | grep rfsoc-streamer

   # Check container logs
   docker logs rfsoc-streamer -f

   # Verify stream configuration
   cat $OCS_CONFIG_DIR/docker-compose.yml | grep -A 20 rfsoc-streamer

   # Test g3 file readability
   python3 << 'EOF'
   import sys
   try:
       import socs
       print("socs library available for g3 reading")
   except ImportError:
       print("socs library not found, install for g3 support")
   EOF

PTP Time Synchronization Issues
--------------------------------

**PTP is not synchronizing**

- Verify ptp4l service is running
- Check network interface is correct
- Ensure firewall allows PTP traffic

**Solution steps:**

.. code-block:: bash

   # Check ptp4l status
   sudo systemctl status ptp4l@eno2np1.service

   # View ptp4l logs
   sudo journalctl -u ptp4l@eno2np1.service -n 50

   # Check PTP clock offset (should be < 100 ns)
   sudo ptp4l -i eno2np1 -m | head -20

   # Verify network interface is correct
   ip link show | grep -E 'UP|mtu'

**System clock not synced to PTP**

- Verify phc2sys service is running
- Ensure ptp4l is running first
- Check CLOCK_REALTIME setting

**Solution steps:**

.. code-block:: bash

   # Check phc2sys status
   sudo systemctl status phc2sys@eno2np1.service

   # Check system time synchronization
   timedatectl status

   # Restart services in correct order
   sudo systemctl restart ptp4l@eno2np1.service
   sleep 5
   sudo systemctl restart phc2sys@eno2np1.service

   # Verify time offset
   chronyc tracking
   # Should show synchronization is healthy

primecam_readout Diagnostic Issues
-----------------------------------

**queen_cli.py commands fail**

- Verify primecam_readout is installed in correct location
- Check OCS queen agent is running
- Ensure board configuration is correct

**Solution steps:**

.. code-block:: bash

   # Verify primecam_readout installation
   ls -la ~/git/primecam_readout/src/queen_cli.py

   # Check queen agent is running
   docker ps | grep queen

   # Test OCS client
   cd ~/git/primecam_readout/src
   python3 queen_cli.py 10  # Test command that returns help

   # Check error output
   python3 queen_cli.py 20 1.1 -a 500 2>&1 | head -20

**Board file permission errors**

- Ensure primecam_readout directories are owned by correct user
- Verify tmp directory exists

**Solution steps:**

.. code-block:: bash

   # SSH into RFSoC board
   ssh xilinx@192.168.2.1<XX>

   # Fix ownership
   sudo chown -R xilinx:xilinx ~/primecam_readout

   # Create tmp directory if needed
   mkdir -p ~/primecam_readout/src/tmp

   # Verify permissions
   ls -la ~/primecam_readout/src/

Getting Help
------------

If you encounter an issue not covered above:

1. Check the :doc:`../daq/index` for usage documentation
2. Review :doc:`dependencies` for dependency-specific issues
3. Check log files:
   - OCS logs: ``docker logs <queen_agent_name>``
   - System logs: ``journalctl -xe``
   - *ccatkidlib* logs: Check ``$root_dir/{{measurement_name}}_ccatkidlib.log``
4. Consult the `primecam_readout documentation <https://github.com/TheJabur/primecam_readout>`_
5. Review the `primecam-ansible setup guide <https://github.com/ccatobs/primecam-ansible>`_
