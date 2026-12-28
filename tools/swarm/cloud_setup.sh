#!/bin/bash
# Setup script for the Claude Code cloud environment. Paste it into the environment's "Setup script" box.
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends g++ cmake ninja-build pkg-config rsync unzip \
  libopenmpi-dev openmpi-bin libhdf5-dev libhdf5-openmpi-dev libfftw3-dev libfftw3-mpi-dev || exit 1
# Use pip wheels: Debian's h5py is built only for the system Python, not the python3 found first in PATH.
python3 -c "import numpy, h5py" 2>/dev/null ||
  python3 -m pip install --break-system-packages --ignore-installed numpy h5py || true
# pybind11 for the python-debug preset. [global] puts its CMake package where find_package looks. Ubuntu's
# pybind11-dev (2.11.1) predates Python 3.13.
python3 -m pip show pybind11-global >/dev/null 2>&1 ||
  python3 -m pip install --break-system-packages "pybind11[global]==3.1.0" || true
