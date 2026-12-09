#!/bin/bash
set -euo pipefail
cd /opt/ZONOS3-Mini
source servers/sgl/scripts/env.sh
exec .venv/bin/python -m zonos3_sgl \
    --model-path hf://Zyphra/ZONOS3-Mini/lm/zonos3_mini \
    --host 127.0.0.1 --port 1919 --attention-backend "${ZONOS3_ATTENTION_BACKEND:-auto}" --cache-type naive \
    --max-running-requests "${ZONOS3_CONCURRENCY:-2}" \
    --cuda-graph-max-bs "${ZONOS3_CONCURRENCY:-2}" \
    --memory-ratio "${ZONOS3_MEMORY_RATIO:-0.5}" --max-prefill-length 256 \
    --steer-bundle assets/steering/studio_bundle_mect60k_x10.json \
    --phoneme-rows hf://Zyphra/ZONOS3-Mini/lm/zonos3_mini/text_rows/pause_tokens_s5000.pt
