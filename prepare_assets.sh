#!/usr/bin/env bash
# Collects the small files the image needs into ./assets (run once, on the laptop that has them).
#   bash prepare_assets.sh
set -euo pipefail

ROOT="$HOME/robot_learning/so101_mujoco"
SCENE_DIR="$HOME/robot_learning/mujoco_menagerie/robotstudio_so101"

mkdir -p assets

# scene: the robot model, meshes and the bowls/bricks scene (keep the LICENSE file that is in this folder)
rm -rf assets/robotstudio_so101
cp -r "$SCENE_DIR" assets/robotstudio_so101

# learned residual physics correction
cp "$ROOT/residual_model.pt" assets/residual_model.pt

# where each demo starts (the raw demos themselves are not needed)
python make_start_states.py "$ROOT/visual_dataset" assets/start_states.npy

echo
du -sh assets
ls -la assets
echo
echo "Check that the scene does not reference files outside its own folder:"
grep -n -E 'include|file=' "assets/robotstudio_so101/inspection_scene.xml" | head -20 || true
