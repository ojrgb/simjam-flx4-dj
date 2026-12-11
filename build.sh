#!/bin/sh
set -eu
cd "$(dirname "$0")"
venv/bin/python -m pip install -q pyinstaller
venv/bin/python -m PyInstaller --noconfirm --onefile --collect-all viam --hidden-import=googleapiclient --add-data 'src/poses.json:.' src/main.py
tar -czf dist/archive.tar.gz meta.json dist/main
