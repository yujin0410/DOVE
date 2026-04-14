#!/usr/bin/env bash
# Paper-faithful SPMC inference + evaluation for DOVE.
#
# Assumes:
#   - pretrained_models/DOVE/  (Stage-2 Final weights) is present
#   - datasets/test/SPMC/ was produced by scripts/prepare_spmc_from_local.py
#
# Paper reference (see inference.sh): only --is_vae_st is enabled; all other
# flags are defaults (upscale=4, sr_noise_step=399, seed=42, dtype=bfloat16,
# save_format=yuv444p, no chunking/tiling).

set -euo pipefail

SPMC_ROOT="${SPMC_ROOT:-datasets/test/SPMC}"
MODEL_PATH="${MODEL_PATH:-pretrained_models/DOVE}"
OUT_DIR="${OUT_DIR:-results/DOVE/SPMC}"
UPSCALE="${UPSCALE:-4}"

# --- Inference (paper default: --is_vae_st only) ---
python inference_script.py \
    --input_dir "${SPMC_ROOT}/LQ-Video" \
    --model_path "${MODEL_PATH}" \
    --output_path "${OUT_DIR}" \
    --upscale "${UPSCALE}" \
    --is_vae_st

# --- Evaluation: paper's 5 metrics ---
python eval_metrics.py \
    --gt   "${SPMC_ROOT}/GT" \
    --pred "${OUT_DIR}" \
    --metrics psnr,ssim,lpips,dists,clipiqa \
    --out  "${OUT_DIR}/eval_rgb"

# --- (Optional) Y-channel + border crop = classical VSR protocol ---
python eval_metrics.py \
    --gt   "${SPMC_ROOT}/GT" \
    --pred "${OUT_DIR}" \
    --metrics psnr,ssim,lpips,dists,clipiqa \
    --test_y_channel --crop 4 \
    --out  "${OUT_DIR}/eval_y_crop4"

echo "Done. Results written to:"
echo "  ${OUT_DIR}/eval_rgb/metrics_*.json"
echo "  ${OUT_DIR}/eval_y_crop4/metrics_*.json"
