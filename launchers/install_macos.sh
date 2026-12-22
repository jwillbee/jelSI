#!/usr/bin/env bash
# macOS Installer & Desktop .app Bundle Creator for jeLLM (Apple Silicon Metal & Intel)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
APP_BUNDLE="$HOME/Desktop/jelLM.app"

echo "=== Installing jelLM for macOS ==="
python3 -m pip install --upgrade pip
python3 -m pip install -r "$PROJECT_ROOT/requirements.txt"
python3 "$PROJECT_ROOT/scripts/generate_icon.py"
python3 "$PROJECT_ROOT/scripts/setup_runtime.py"

mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"

cat > "$APP_BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>jeLLM</string>
  <key>CFBundleDisplayName</key><string>jeLLM</string>
  <key>CFBundleIdentifier</key><string>local.jellm.desktop</string>
  <key>CFBundleVersion</key><string>1.0.0</string>
  <key>CFBundleExecutable</key><string>jellm-launch</string>
  <key>CFBundlePackageType</key><string>APPL</string>
</dict>
</plist>
EOF

cat > "$APP_BUNDLE/Contents/MacOS/jellm-launch" <<EOF
#!/usr/bin/env bash
cd "$PROJECT_ROOT"
exec python3 "$PROJECT_ROOT/run_jellm.py"
EOF

chmod +x "$APP_BUNDLE/Contents/MacOS/jellm-launch"
cp "$PROJECT_ROOT/assets/jellm.png" "$APP_BUNDLE/Contents/Resources/jellm.png" || true

echo "Created macOS Desktop App: $APP_BUNDLE"
