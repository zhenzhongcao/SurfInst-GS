#!/usr/bin/env bash
# Launch Interactive Viser 3DGS Instance Studio (Segmentation, Open-Vocab Query & Scene Editing)
# Usage: bash scripts/run_viser_studio.sh <SCENE_OUT_DIR> [PORT]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${1:?Usage: bash scripts/run_viser_studio.sh <SCENE_OUT_DIR> [PORT]}"
PORT="${2:-8080}"
DUALMAP_PY="${DUALMAP_PY:-$HOME/miniconda3/envs/dualmap/bin/python}"

cd "$REPO_ROOT/dualmap"
exec "$DUALMAP_PY" -m applications.gs_instance_studio --data_dir "$DATA_DIR" --port "$PORT"
