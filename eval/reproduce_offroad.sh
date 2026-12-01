#!/usr/bin/env bash
# Reproduce the off-road tables of the RELLIS-3D fine-tuning report (ECEN 689, Texas A&M, 2026):
#   Table 2  RELLIS-3D test split:  AURC, AUSE, rho, MAE, RMSE, NLL, seam
#   Table 4  KITTI and TartanDrive 2.0, zero-shot:  AUSE, rho, MAE, seam (NLL also computed)
# then print each row next to the published value (eval/offroad_tables.py).
#
# Rows (checkpoints in $CKPT_DIR, file names as published):
#   mast3r_conf    MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth  (naver/mast3r; confidence as uncertainty)
#   released       trust3r_niw_mast3r_224.pth                            (SingleBicycle/Trust3R)
#   1a, 1a_4ep     trust3r_niw_rellis_224_1a{,_4ep}.pth                   (Table 2 only)
#   2Rk, 2Rk_4ep   trust3r_niw_zxy_rellis_224_2Rk{,_4ep}.pth
#   2Rk_releasedGR, 2Rk_4ep_releasedGR
#                  trust3r_niw_zxy_rellis_224_2Rk{,_4ep}_releasedGR.pth  (Table 4 only)
# The fine-tuned files are at https://huggingface.co/tamu-ecen689-team2/trust3r-offroad.
#
# Data (preprocessed-Waymo roots are the folders holding <split>/waymo_pairs.npz):
#   RELLIS_ROOT       dust3r/datasets_preprocess/preprocess_rellis.py output, e.g. data/rellis_waymo_512
#   TARTANDRIVE_ROOT  dust3r/datasets_preprocess/preprocess_tartandrive.py output, e.g. data/tartandrive_waymo_512
#   KITTI_ROOT        dust3r/datasets_preprocess/preprocess_kitti_depth.py output (val_selection_cropped)
#
# Protocol (as published): 224 px center crop, every pair of the split, view 1 scored against its own LiDAR depth,
# per-image Sim(3) alignment for AURC / AUSE / rho / MAE / RMSE, NLL without alignment. One method and one
# benchmark per evaluate_uq.py call: rho is computed on a 200k-point subsample from one RNG stream per call, so
# other groupings change rho in the third decimal. Seam: eval/seam_eval.py on the same pairs.
#
# Usage, from the repository root:
#   CKPT_DIR=checkpoints RELLIS_ROOT=data/rellis_waymo_512 TARTANDRIVE_ROOT=data/tartandrive_waymo_512 \
#   KITTI_ROOT=data/kitti_val_selection_processed_dust3r bash eval/reproduce_offroad.sh
# Options: TABLES="2" or "4" (default "2 4"); STEPS="metrics" or "seam" (default both); OUT_DIR (default
# eval_out/offroad). A run whose output already exists is skipped, so an interrupted run resumes.
# Runtime on one RTX A4500 Laptop GPU (16 GB): about 30 min per row and step on RELLIS test (16,625 pairs),
# 9 min on TartanDrive (4,343), 3 min on KITTI (974); 8.4 h for everything.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO/dust3r:$REPO:${PYTHONPATH:-}"
export OPENCV_IO_ENABLE_OPENEXR=1
PY="${PY:-python}"

CKPT_DIR="${CKPT_DIR:-$REPO/checkpoints}"
RELLIS_ROOT="${RELLIS_ROOT:-$REPO/data/rellis_waymo_512}"
TARTANDRIVE_ROOT="${TARTANDRIVE_ROOT:-$REPO/data/tartandrive_waymo_512}"
KITTI_ROOT="${KITTI_ROOT:-$REPO/data/kitti_val_selection_processed_dust3r}"
OUT_DIR="${OUT_DIR:-$REPO/eval_out/offroad}"
TABLES="${TABLES:-2 4}"
STEPS="${STEPS:-metrics seam}"

declare -A CKPT=(
  [mast3r_conf]=MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
  [released]=trust3r_niw_mast3r_224.pth
  [1a]=trust3r_niw_rellis_224_1a.pth
  [1a_4ep]=trust3r_niw_rellis_224_1a_4ep.pth
  [2Rk]=trust3r_niw_zxy_rellis_224_2Rk.pth
  [2Rk_4ep]=trust3r_niw_zxy_rellis_224_2Rk_4ep.pth
  [2Rk_releasedGR]=trust3r_niw_zxy_rellis_224_2Rk_releasedGR.pth
  [2Rk_4ep_releasedGR]=trust3r_niw_zxy_rellis_224_2Rk_4ep_releasedGR.pth
)
# benchmark name (as published: it labels the output rows) and dataset expression
declare -A BENCH=(
  [rellis]="RELLIS:Waymo(split='test', ROOT='$RELLIS_ROOT/test', resolution=224, aug_crop=0)"
  [tartandrive]="TARTANDRIVE:Waymo(split='test', ROOT='$TARTANDRIVE_ROOT/test', resolution=224, aug_crop=0)"
  [kitti]="KITTI:KITTIDust3RProcessed(split='test', ROOT='$KITTI_ROOT', resolution=224, aug_crop=0)"
)
TABLE2_ROWS=(mast3r_conf released 1a 1a_4ep 2Rk 2Rk_4ep)
TABLE4_ROWS=(mast3r_conf released 2Rk 2Rk_4ep 2Rk_releasedGR 2Rk_4ep_releasedGR)

stamp() { echo "[$(date '+%F %T')] $*"; }

run_metrics() {  # dataset row
  local ds=$1 row=$2 ckpt="$CKPT_DIR/${CKPT[$2]}" out="$OUT_DIR/$1/$2"
  [ -f "$out/table1_uq.csv" ] && { stamp "skip metrics $ds/$row (done)"; return; }
  local model
  model="$("$PY" - "$ckpt" <<'PY'
import sys, torch
print(torch.load(sys.argv[1], map_location="cpu", weights_only=False)["args"].model)
PY
)"
  local method_args
  if [ "$row" = mast3r_conf ]; then
    method_args=(--methods conf --ckpt_conf "$ckpt" --mc_samples 16 --model_conf "$model")
  else
    method_args=(--methods ours_niw_epi --ckpt_niw "$ckpt" --do_nll --nll_no_sim3 1)
  fi
  stamp "metrics $ds/$row"
  mkdir -p "$out"
  "$PY" "$REPO/eval/evaluate_uq.py" --benchmarks "${BENCH[$ds]}" --model "$model" "${method_args[@]}" \
    --max_pairs 0 --pair_stride 1 --scene_fraction 1.0 --subset_seed 0 --sim3_align --out_dir "$out" \
    > "$out.log" 2>&1
}

run_seam() {  # dataset row
  local ds=$1 row=$2 out="$OUT_DIR/$1/$2/seam"
  [ -f "$out/metrics.json" ] && { stamp "skip seam $ds/$row (done)"; return; }
  local method=ours_niw_epi
  [ "$row" = mast3r_conf ] && method=conf
  stamp "seam $ds/$row"
  mkdir -p "$out"
  "$PY" "$REPO/eval/seam_eval.py" --ckpt "$CKPT_DIR/${CKPT[$row]}" --method "$method" \
    --benchmark "${BENCH[$ds]#*:}" --out_dir "$out" > "$out.log" 2>&1
}

jobs=()
for t in $TABLES; do
  case "$t" in
    2) for r in "${TABLE2_ROWS[@]}"; do jobs+=("rellis $r"); done ;;
    4) for ds in kitti tartandrive; do for r in "${TABLE4_ROWS[@]}"; do jobs+=("$ds $r"); done; done ;;
    *) echo "unknown table '$t' (expected 2 or 4)" >&2; exit 1 ;;
  esac
done
for j in "${jobs[@]}"; do
  read -r ds row <<< "$j"
  [ -f "$CKPT_DIR/${CKPT[$row]}" ] || { echo "missing checkpoint $CKPT_DIR/${CKPT[$row]}" >&2; exit 1; }
done

for step in $STEPS; do
  for j in "${jobs[@]}"; do
    read -r ds row <<< "$j"
    case "$step" in
      metrics) run_metrics "$ds" "$row" ;;
      seam)    run_seam "$ds" "$row" ;;
      *) echo "unknown step '$step' (expected metrics or seam)" >&2; exit 1 ;;
    esac
  done
done
stamp "all runs done"
"$PY" "$REPO/eval/offroad_tables.py" --out_dir "$OUT_DIR" --tables $TABLES
