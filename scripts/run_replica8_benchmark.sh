#!/usr/bin/env bash
# Reproduce SurfInst-GS (Stage I + Stage II + Rendering Evaluation) across all 8 Replica scenes.
# Usage: bash scripts/run_replica8_benchmark.sh <REPLICA_ROOT> [OUT_ROOT]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPLICA_ROOT="${1:?Usage: bash scripts/run_replica8_benchmark.sh <REPLICA_ROOT> [OUT_ROOT]}"
OUT_ROOT="${2:-$REPO_ROOT/output/replica8}"

DUALMAP_PY="${DUALMAP_PY:-$HOME/miniconda3/envs/dualmap/bin/python}"
GSICP_PY="${GSICP_PY:-$HOME/miniconda3/envs/gsicpslam/bin/python}"
CAM_CFG="$REPO_ROOT/slam/configs/Replica/caminfo.txt"

SCENES=(room0 room1 room2 office0 office1 office2 office3 office4)
PORT=19530

for sc in "${SCENES[@]}"; do
  echo "============================================================"
  echo "[SurfInst-GS] Running scene: $sc"
  echo "============================================================"
  OUT_DIR="$OUT_ROOT/surfinst_${sc}"
  bash "$REPO_ROOT/scripts/run_surfinst_online.sh" "$REPLICA_ROOT/$sc" "$OUT_DIR" "$PORT"
  PORT=$((PORT + 1))

  echo "[SurfInst-GS] Running Stage II (~4s Lightweight Purification) on $sc ..."
  "$DUALMAP_PY" "$REPO_ROOT/scripts/run_lightweight_stage2.py" \
    --data_dir "$OUT_DIR" \
    --dataset_dir "$REPLICA_ROOT/$sc" \
    --cam_cfg "$CAM_CFG"

  echo "[SurfInst-GS] Evaluating rendering & geometry on $sc ..."
  "$GSICP_PY" "$REPO_ROOT/slam/eval_gs_render.py" \
    --ply "$OUT_DIR/scene.ply" \
    --dataset_dir "$REPLICA_ROOT/$sc" \
    --traj_est "$OUT_DIR/traj_est.npy" \
    --cam_cfg "$CAM_CFG" \
    --out_json "$OUT_DIR/eval_render.json"
done

echo "[SurfInst-GS] All 8 Replica scenes completed -> $OUT_ROOT"
