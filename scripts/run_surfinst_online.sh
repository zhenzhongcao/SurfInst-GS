#!/usr/bin/env bash
# Stage I: SurfInst-GS Real-Time Surface-Aligned Contrastive 3DGS SLAM (~30 FPS)
# Usage: bash scripts/run_surfinst_online.sh <REPLICA_SCENE_DIR> <OUT_DIR> [PORT]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENE_DIR="${1:?Usage: bash scripts/run_surfinst_online.sh <SCENE_DIR> <OUT_DIR> [PORT]}"
OUT_DIR="${2:?Usage: bash scripts/run_surfinst_online.sh <SCENE_DIR> <OUT_DIR> [PORT]}"
PORT="${3:-19527}"

CAM_CFG="${CAM_CFG:-$REPO_ROOT/slam/configs/Replica/caminfo.txt}"
DS_RATE="${DS_RATE:-10}"
KEYFRAME_TH="${KEYFRAME_TH:-0.7}"
OVERLAPPED_TH="${OVERLAPPED_TH:-5e-4}"
MAX_CORR_DIST="${MAX_CORR_DIST:-0.02}"
TRACKABLE_OPACITY_TH="${TRACKABLE_OPACITY_TH:-0.05}"
OVERLAPPED_TH2="${OVERLAPPED_TH2:-5e-5}"
POLISH_ITERS="${POLISH_ITERS:-1500}"
SEM_STRIDE="${SEM_STRIDE:-10}"
SEM_PROFILE="${SEM_PROFILE:-fast}"

# Ablation toggles (default: full SurfInst-GS Stage I)
CONTRASTIVE_INST_GS="${CONTRASTIVE_INST_GS:-1}"
FLATNESS_REG="${FLATNESS_REG:-1}"
NO_INST_SPLIT="${NO_INST_SPLIT:-0}"

DUALMAP_PY="${DUALMAP_PY:-$HOME/miniconda3/envs/dualmap/bin/python}"
GSICP_PY="${GSICP_PY:-$HOME/miniconda3/envs/gsicpslam/bin/python}"

EXTRA_FLAGS=()
[[ "$CONTRASTIVE_INST_GS" == "1" ]] && EXTRA_FLAGS+=("--contrastive_inst_gs")
[[ "$FLATNESS_REG" == "1" ]] && EXTRA_FLAGS+=("--enable_flatness_reg")
[[ "$NO_INST_SPLIT" == "1" ]] && EXTRA_FLAGS+=("--no_inst_split")

mkdir -p "$OUT_DIR"
OUT_DIR_ABS="$(cd "$OUT_DIR" && pwd)"

echo "[SurfInst-GS] Starting Async 2D Semantic Worker (profile=$SEM_PROFILE, port=$PORT) ..."
(
  cd "$REPO_ROOT/dualmap"
  export SURFINST_MODEL_DIR="$REPO_ROOT/model"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$DUALMAP_PY" -m applications.gs_semantic_worker \
    --port "$PORT" --profile "$SEM_PROFILE"
) &
WORKER_PID=$!

cleanup() {
  if kill -0 "$WORKER_PID" 2>/dev/null; then
    kill "$WORKER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# Wait until SemanticWorker is actually listening on 127.0.0.1:$PORT
echo "[SurfInst-GS] Waiting for SemanticWorker on 127.0.0.1:$PORT ..."
for _i in $(seq 1 300); do
  if ! kill -0 "$WORKER_PID" 2>/dev/null; then
    echo "[SurfInst-GS] ERROR: SemanticWorker exited before listening!"
    exit 1
  fi
  if "$GSICP_PY" -c "
import sys
port_hex = f'{$PORT:04X}'
with open('/proc/net/tcp') as f:
    for line in f.readlines()[1:]:
        cols = line.split()
        if len(cols) >= 4 and cols[3] == '0A' and cols[1].endswith(':' + port_hex):
            sys.exit(0)
sys.exit(1)
" 2>/dev/null; then
    echo "[SurfInst-GS] SemanticWorker is ready on port $PORT."
    break
  fi
  sleep 1
done

echo "[SurfInst-GS] Starting Surface-Aligned Contrastive 3DGS SLAM ..."
cd "$REPO_ROOT/slam"
OMP_NUM_THREADS=8 MKL_NUM_THREADS=4 "$GSICP_PY" -W ignore gs_icp_slam.py \
  --dataset_path "$SCENE_DIR" \
  --config "$CAM_CFG" \
  --output_path "$OUT_DIR_ABS" \
  --keyframe_th "$KEYFRAME_TH" \
  --knn_maxd 99999.0 \
  --overlapped_th "$OVERLAPPED_TH" \
  --max_correspondence_distance "$MAX_CORR_DIST" \
  --trackable_opacity_th "$TRACKABLE_OPACITY_TH" \
  --overlapped_th2 "$OVERLAPPED_TH2" \
  --downsample_rate "$DS_RATE" \
  --semantic_port "$PORT" \
  --semantic_stride "$SEM_STRIDE" \
  --polish_iters "$POLISH_ITERS" \
  --skip_eval \
  --save_results \
  "${EXTRA_FLAGS[@]}"

wait "$WORKER_PID" || true
echo "[SurfInst-GS] Stage I complete -> $OUT_DIR_ABS"
