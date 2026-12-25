#!/usr/bin/env bash
# Run inside the virtual environment described in README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
rust="${CARGO_TARGET_DIR:-$root/target}/release"
out="${MSD_DIST:-$root/dist/portable}"
mkdir -p "$out" "$root/target"
cargo build --release --locked --workspace
data=()
for item in g1.xml wet.xml dry_station.xml wet_physics.xml physical_catalog.json evaluation_scenarios.json sharpa_pair.xml sharpa_left_body.xml sharpa_right_body.xml grasp_profiles.json g1_links.json sensor_rig.json simulation_limits.json geometry.npz lab_style.qss; do
  data+=(--add-data "$root/arm_lab/$item:.")
done
data+=(--add-data "$root/arm_lab/sharpa:sharpa")
platform=()
case "$(uname -s)" in
  Darwin) data+=(--add-binary "$rust/libskydive_control_fast.dylib:."); platform=(--windowed --osx-bundle-identifier org.myskydive.lab);;
  Linux) data+=(--add-binary "$rust/libskydive_control_fast.so:."); platform=(--console);;
  *) echo 'Use build.ps1 on Windows.' >&2; exit 1 ;;
esac
python -m PyInstaller --noconfirm --onedir --name MSD-WetLab --specpath "$root/target" \
  --distpath "$out" --workpath "$root/target/py-unix" \
  --hidden-import robot_runtime --hidden-import sensor_runtime --collect-all moderngl --collect-all glcontext --hidden-import _moderngl \
  --collect-binaries mujoco --collect-binaries glfw --collect-all cv2 \
  --exclude-module matplotlib --exclude-module PySide6 --exclude-module tkinter \
  "${platform[@]}" "${data[@]}" arm_lab/g1_app.py
if [[ "$(uname -s)" = Darwin ]]; then
  app="$out/MSD-WetLab.app"
  exe="$app/Contents/MacOS"
  /usr/libexec/PlistBuddy -c 'Add :NSCameraUsageDescription string MySkyDive reads a camera only when explicitly selected in the local monitor.' "$app/Contents/Info.plist"
  /usr/libexec/PlistBuddy -c 'Add :NSMicrophoneUsageDescription string MySkyDive uses the microphone when robot voice is enabled.' "$app/Contents/Info.plist"
  docs="$app/Contents/Resources"
else
  exe="$out/MSD-WetLab"
  docs="$exe"
fi
for cmd in myskydive myskydive-gui; do
  install -m755 "$rust/$cmd" "$exe/$cmd"
done
cp arm_lab/{WetLab.md,HARNESS.md,PHYSICS.md,LIVE_PROTOCOL.md,ROBOT_IO.md,LICENSE-GenieSimAssets.txt} "$docs/"
if [[ "$(uname -s)" = Darwin ]]; then
  codesign --force --deep --sign - "$app"
  codesign --verify --deep --strict "$app"
  ditto -c -k --keepParent "$app" "$out/MSD-macOS-$(uname -m).zip"
else
  tar -C "$out" -czf "$out/MSD-Linux-$(uname -m).tar.gz" MSD-WetLab
fi
