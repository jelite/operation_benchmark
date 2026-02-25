#!/bin/bash

MODEL="mistralai/Mistral-7B-Instruct-v0.3"
SCRIPT="/workspace/benchmark/mistral_component_cudagraph_bench.py"
CSV_DIR="/workspace/benchmark/mistral_7b"

# ncu --set full \
nsys profile -t cuda,nvtx --cuda-graph node -o gh -f true \
python ${SCRIPT} \
  --model ${MODEL} \
  --dummy_params \
  --batch 128 \
  --prefill 1 \
  --prompt 3 \
  --kv 2000 \
  --kv-beta 60 \
  --dtype bf16 \
  --attn_backend flashinfer \
  --iter 100

