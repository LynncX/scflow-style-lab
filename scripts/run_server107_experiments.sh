#!/usr/bin/env bash
# Server 107 one-click runner for SCFlow (A5_Full_Ours) main experiment,
# controlled ablation suite, and CSU-30 x 8-style showcase.
#
# Usage (from scflow-style-lab repo root):
#   MANIFEST_800=/path/to/coco_wikiart_800.jsonl bash scripts/run_server107_experiments.sh p0
#   MANIFEST_800=/path/to/coco_wikiart_800.jsonl bash scripts/run_server107_experiments.sh p1
#   bash scripts/run_server107_experiments.sh p2
#   MANIFEST_800=/path/to/coco_wikiart_800.jsonl bash scripts/run_server107_experiments.sh p3
#   MANIFEST_800=/path/to/coco_wikiart_800.jsonl bash scripts/run_server107_experiments.sh all
#
# Optional env vars:
#   PYTHON_BIN   (default: python)
#   CUDA_VISIBLE_DEVICES (e.g. 0)
#   OUT_BASE     (default: runs/server107_opt_v1)
#   RESUME_FLAG  (default: --resume, set empty to overwrite)

set -euo pipefail

STAGE="${1:-p0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUT_BASE="${OUT_BASE:-runs/server107_opt_v1}"
RESUME_FLAG="${RESUME_FLAG:---resume}"
MANIFEST_800="${MANIFEST_800:-}"

require_manifest_800() {
  if [[ -z "${MANIFEST_800}" || ! -f "${MANIFEST_800}" ]]; then
    echo "[ERROR] Please set MANIFEST_800 to the exact 800-pair COCO x WikiArt JSONL used by the baseline." >&2
    echo "Example: MANIFEST_800=/data/.../coco_wikiart_800.jsonl bash $0 ${STAGE}" >&2
    exit 1
  fi
}

run_one() {
  local cfg="$1"
  local manifest="$2"
  local out_dir="$3"
  shift 3
  echo ""
  echo "=================================================================="
  echo "[RUN] cfg=${cfg} | out=${out_dir}"
  echo "=================================================================="
  mkdir -p "${out_dir}"
  "${PYTHON_BIN}" src/runner.py "${cfg}" \
    --set "manifest=${manifest}" \
    --set "scflow.stage_offload=false" \
    "$@" \
    --out-dir "${out_dir}" \
    ${RESUME_FLAG}
}

run_preflight() {
  echo "[PREFLIGHT] Running optimization unit & backward-compatibility tests..."
  "${PYTHON_BIN}" scripts/test_scflow_optimizations.py
}

run_p0() {
  require_manifest_800
  run_preflight
  # P0: Main experiment — our final A5_Full_Ours method on the exact 800-pair benchmark
  run_one "configs/scflow_optimized.yaml" "${MANIFEST_800}" "${OUT_BASE}/main_A5_full_ours"
}

run_p1() {
  require_manifest_800
  # P1: Core ablation rows on 800 pairs (A0 reuses prior baseline; A5 reuses P0 output)
  run_one "configs/ablation/A2_sdedit_debias.yaml" "${MANIFEST_800}" "${OUT_BASE}/ablation_A2_sdedit_debias"
  run_one "configs/ablation/A3_ddim_inv.yaml"      "${MANIFEST_800}" "${OUT_BASE}/ablation_A3_ddim_inv"
  run_one "configs/ablation/A4_plus_ortho.yaml"    "${MANIFEST_800}" "${OUT_BASE}/ablation_A4_plus_ortho"
  run_one "configs/ablation/LOO_no_ortho.yaml"     "${MANIFEST_800}" "${OUT_BASE}/ablation_LOO_no_ortho"
}

run_p2() {
  # P2: CSU Core 30 campus photos x 8 WikiArt styles = 240 pairs (107 showcase)
  local csu_manifest="dataset/csu_campus_v1/manifests/csu_core30_x_8styles_server107.jsonl"
  if [[ ! -f "${csu_manifest}" ]]; then
    echo "[ERROR] Missing ${csu_manifest}. Please ensure dataset/csu_campus_v1 is synced." >&2
    exit 1
  fi
  run_one "configs/scflow_optimized_csu30.yaml" "${csu_manifest}" "${OUT_BASE}/csu30_x_8styles_ours"
}

run_p3() {
  require_manifest_800
  # P3 (optional): Full A0/A1 rerun (if strict same-machine check desired) + multi-ref fusion + alpha sweep
  run_one "configs/ablation/A0_orig_baseline.yaml" "${MANIFEST_800}" "${OUT_BASE}/ablation_A0_orig_baseline"
  run_one "configs/ablation/A1_mid_slerp.yaml"     "${MANIFEST_800}" "${OUT_BASE}/ablation_A1_mid_slerp"
  for mode in mean weighted; do
    run_one "configs/scflow_optimized.yaml" "${MANIFEST_800}" "${OUT_BASE}/multiref_${mode}" \
      --set "scflow.style_fusion=${mode}" \
      --set "scflow.style_norm_preserve=false"
  done
  for alpha in 0.20 0.60; do
    run_one "configs/scflow_optimized.yaml" "${MANIFEST_800}" "${OUT_BASE}/alpha_${alpha}" \
      --set "scflow.ortho_style_alpha=${alpha}"
  done
}

case "${STAGE}" in
  preflight) run_preflight ;;
  p0) run_p0 ;;
  p1) run_p1 ;;
  p2) run_p2 ;;
  p3) run_p3 ;;
  all) run_p0; run_p1; run_p2 ;;
  *)
    echo "Unknown stage: ${STAGE}. Use one of: preflight | p0 | p1 | p2 | p3 | all" >&2
    exit 2
    ;;
esac

echo ""
echo "[DONE] Stage '${STAGE}' completed under: ${OUT_BASE}"
