#!/usr/bin/env bash
set -euo pipefail

# Paths can be overridden via environment variables when invoking the script.
INPUT_GLOB=${INPUT_GLOB:-/home/unlimitediw/workspace/datasets/Toucan-1.5M-HAS/*.jsonl}
TOKENIZER_MODEL=${TOKENIZER_MODEL:-/home/unlimitediw/workspace/models/Qwen3-1.7B/}
OUTPUT_PREFIX=${OUTPUT_PREFIX:-/home/unlimitediw/workspace/datasets/Toucan-1.5M-HAS-tokenized/megatron/qw}

# Tune these for your CPU.
WORKERS=${WORKERS:-16}
PARTITIONS=${PARTITIONS:-16}
LOG_INTERVAL=${LOG_INTERVAL:-100000}

cd /home/unlimitediw/workspace/Megatron-LM

python tools/preprocess_data.py \
  --input "${INPUT_GLOB}" \
  --output-prefix "${OUTPUT_PREFIX}" \
  --json-keys text \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model "${TOKENIZER_MODEL}" \
  --append-eod \
  --workers "${WORKERS}" \
  --partitions "${PARTITIONS}" \
  --log-interval "${LOG_INTERVAL}"


