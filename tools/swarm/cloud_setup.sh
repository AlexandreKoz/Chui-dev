#!/bin/bash
# Setup script for the Claude Code cloud environment. Paste it into the environment's "Setup script" box.
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends g++ cmake ninja-build pkg-config rsync unzip \
  libopenmpi-dev openmpi-bin libhdf5-dev libhdf5-openmpi-dev libfftw3-dev libfftw3-mpi-dev || exit 1
# Use pip wheels: Debian's h5py is built only for the system Python, not the python3 found first in PATH.
python3 -c "import numpy, h5py" 2>/dev/null ||
  python3 -m pip install --break-system-packages --ignore-installed numpy h5py || true
