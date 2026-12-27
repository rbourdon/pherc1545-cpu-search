#!/usr/bin/env bash
# Everything rebuild_sheet.py needs on a clean Ubuntu 24.04: a C compiler, FFTW and a Python environment in ./venv
set -e
cd "$(dirname "$0")"
SUDO=$([ "$(id -u)" = 0 ] || echo sudo)
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq gcc libfftw3-dev python3-venv
python3 -m venv venv
venv/bin/pip install -q -r requirements.txt
venv/bin/python -c "import backproject; backproject.library(); print('ready')"
