#!/bin/sh
set -eu
cd "$(dirname "$0")"
PYTHON=${BRIDGE_PYTHON:-python3}
"$PYTHON" -c 'import sys; assert sys.version_info >= (3,12), "Se necesita Python 3.12 o posterior"'
for tool in ssh ssh-keygen; do
  command -v "$tool" >/dev/null || { echo "Falta $tool. Instala OpenSSH."; exit 1; }
done
if [ ! -x .venv/bin/python ]; then
  "$PYTHON" -m venv .venv
fi
if ! .venv/bin/python -c 'from PySide6.QtWidgets import QApplication; import keyring' 2>/dev/null; then
  .venv/bin/python -m pip install 'PySide6-Essentials==6.12.1' 'keyring==25.7.0'
fi
exec .venv/bin/python studio.py
