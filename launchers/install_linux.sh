#!/usr/bin/env bash
# Linux Installer & Desktop Launcher (.desktop) Creator for jeLLM
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "=== Installing jeLLM for Linux ==="
python3 -m pip install --upgrade pip
python3 -m pip install -r "$PROJECT_ROOT/requirements.txt"
python3 "$PROJECT_ROOT/scripts/generate_icon.py"
python3 "$PROJECT_ROOT/scripts/setup_runtime.py"

DESKTOP_CONTENT="[Desktop Entry]
Type=Application
Name=jelLM
Comment=jel Language Model for 16GB RAM Hardware
Exec=python3 \"$PROJECT_ROOT/run_jellm.py\"
Path=$PROJECT_ROOT
Icon=$PROJECT_ROOT/assets/jellm.png
Terminal=false
Categories=Development;Utility;Science;
"

mkdir -p "$HOME/.local/share/applications" "$HOME/Desktop"
printf "%s" "$DESKTOP_CONTENT" > "$HOME/.local/share/applications/jellm.desktop"
printf "%s" "$DESKTOP_CONTENT" > "$HOME/Desktop/jellm.desktop"
chmod +x "$HOME/.local/share/applications/jellm.desktop" "$HOME/Desktop/jellm.desktop"

echo "Created Linux Desktop button: $HOME/Desktop/jellm.desktop"
