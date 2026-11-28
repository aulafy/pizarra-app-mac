#!/bin/zsh
# Crea Pizarra.app (en ~/Applications por defecto): una app del Mac que abre Pizarra en su propia ventana usando
# esta carpeta del proyecto y su entorno (.venv). No copia vídeos, modelos ni datos: si se mueve la carpeta del
# proyecto, hay que volver a crear la app.
# Uso: desktop/build_app.sh [carpeta_destino]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$HOME/Applications}"
APP="$DEST/Pizarra.app"
mkdir -p "$DEST"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

# icono a partir del logo (todas las resoluciones que pide macOS)
ICONSET="$(mktemp -d)/Pizarra.iconset"; mkdir -p "$ICONSET"
for s in 16 32 128 256 512; do
  sips -z $s $s "$ROOT/assets/logo512.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
  d=$((s * 2)); [ $d -le 1024 ] && sips -z $d $d "$ROOT/assets/logo512.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/Pizarra.icns"

cat > "$APP/Contents/MacOS/Pizarra" <<EOF
#!/bin/zsh
# Lanzador de Pizarra: ventana propia con el servidor local del proyecto
cd "$ROOT"
exec "$ROOT/.venv/bin/python" -W ignore "$ROOT/desktop/pizarra_app.py"
EOF
chmod +x "$APP/Contents/MacOS/Pizarra"

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Pizarra</string>
  <key>CFBundleDisplayName</key><string>Pizarra</string>
  <key>CFBundleIdentifier</key><string>local.pizarra.app</string>
  <key>CFBundleVersion</key><string>0.1</string>
  <key>CFBundleShortVersionString</key><string>0.1</string>
  <key>CFBundleExecutable</key><string>Pizarra</string>
  <key>CFBundleIconFile</key><string>Pizarra</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSApplicationCategoryType</key><string>public.app-category.sports</string>
</dict></plist>
EOF
echo "Creada: $APP"
