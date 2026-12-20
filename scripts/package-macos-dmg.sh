#!/usr/bin/env bash
set -euo pipefail

BIN_PATH="${1:-target/release/locail}"
OUT_DMG="${2:-dist/locail-macos-arm64.dmg}"
VERSION="${3:-0.9.0}"

STAGE="/tmp/locail-app-stage"
APP="$STAGE/locAIl.app"

rm -rf "$STAGE"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" dist

cp "$BIN_PATH" "$APP/Contents/MacOS/locail-bin"
chmod +x "$APP/Contents/MacOS/locail-bin"

cat > "$APP/Contents/MacOS/locail" <<'WRAPPER'
#!/usr/bin/env bash
DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$HOME/Library/Caches/locail"
mkdir -p "$LOG_DIR"
# Ensure macOS LaunchServices GUI apps inherit Homebrew, local CLI, and Antigravity app binaries
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin:$HOME/Library/Application Support/Antigravity/bin:/Applications/Antigravity.app/Contents/Resources/app/bin:$PATH"
# Singleton check: if already running, just open Studio UI without spawning a second daemon
if curl -sf --max-time 2 http://127.0.0.1:7777/health >/dev/null 2>&1; then
  open "http://127.0.0.1:7777"
  exit 0
fi
# Use exec so macOS LaunchServices keeps the daemon alive as the .app process itself
exec "$DIR/locail-bin" up > "$LOG_DIR/locail.log" 2>&1
WRAPPER
chmod +x "$APP/Contents/MacOS/locail"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>locAIl</string>
  <key>CFBundleDisplayName</key>
  <string>locAIl Studio</string>
  <key>CFBundleIdentifier</key>
  <string>dev.locail.studio</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleExecutable</key>
  <string>locail</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
PLIST

ln -s /Applications "$STAGE/Applications"
cp config.example.toml .locailignore README.md LICENSE "$STAGE/"

echo "Staged locAIl.app in $STAGE (ready for hdiutil -> $OUT_DMG)"
