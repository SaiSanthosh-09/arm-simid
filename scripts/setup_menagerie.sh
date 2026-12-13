#!/usr/bin/env bash
# Fetch the MuJoCo Menagerie robot models (Franka Panda lives here).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
if [ ! -d third_party/mujoco_menagerie ]; then
  git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
else
  echo "Menagerie already present."
fi
